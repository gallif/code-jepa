from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from code_jepa.config import ExperimentConfig
from code_jepa.data.packer import PackedExample, masked_unit_targets, pack_context_row, pack_record


class HierarchicalJsonlDataset(Dataset):
    def __init__(
        self,
        jsonl: str | Path,
        tokenizer: PreTrainedTokenizerBase,
        cfg: ExperimentConfig,
        split: str | None = None,
        max_samples: int | None = None,
        skip_dropped: bool = True,
        shuffle_descriptions: bool | None = None,
    ):
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.examples: list[PackedExample] = []
        self.dropped = 0
        path = Path(jsonl)
        if shuffle_descriptions is None:
            shuffle_descriptions = bool(cfg.data.shuffle_descriptions) and split == cfg.data.split
        records = []
        with path.open() as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if split and record.get("split") not in (None, split):
                    continue
                records.append(record)
        if cfg.data.extra_train and split == cfg.data.split:  # X3b: extra training records
            for extra in cfg.data.extra_train:
                with open(extra) as handle:
                    records += [r for r in map(json.loads, filter(str.strip, handle))
                                if r.get("split") in (None, split)]
        overrides = _shuffled_texts(records, cfg) if shuffle_descriptions else [None] * len(records)
        self.shuffled = bool(shuffle_descriptions)
        # X3: paraphrases, training split only.
        use_para = bool(cfg.data.paraphrases) and split == cfg.data.split
        if use_para and shuffle_descriptions:
            raise ValueError("data.paraphrases and data.shuffle_descriptions cannot be combined")
        if use_para and not 0.0 <= cfg.data.paraphrase_prob <= 1.0:
            raise ValueError(f"data.paraphrase_prob must be in [0, 1], got {cfg.data.paraphrase_prob}")
        self.paraphrases = load_paraphrases(cfg.data.paraphrases) if use_para else {}
        self.records: list[dict] = []
        for record, override in zip(records, overrides):
            packed = pack_record(record, tokenizer, cfg, text_override=override)
            if packed.dropped:
                self.dropped += 1
                if skip_dropped:
                    continue
            self.examples.append(packed)
            self.records.append(record)
            if max_samples is not None and len(self.examples) >= max_samples:
                break
        if not self.examples:
            raise ValueError(f"no usable records in {path} (dropped={self.dropped})")
        # X2: held-out-unit context rows, built per access. Training draws a target at random each time;
        # every other split uses a fixed target per example, so evaluation is repeatable.
        mcfg = cfg.objectives.masked_nodes
        self.masked = bool(mcfg.enabled)
        if self.masked and list(mcfg.levels) != ["unit"]:
            raise ValueError(f"masked_nodes.levels must be [unit] (only units are implemented), got {mcfg.levels!r}")
        if self.masked and mcfg.target not in ("no_detach", "detach", "ema"):
            raise ValueError(f"masked_nodes.target must be no_detach | detach | ema, got {mcfg.target!r}")
        self.mask_targets = (
            [masked_unit_targets(ex.nodes, mcfg.min_units) for ex in self.examples] if self.masked else []
        )
        self.mask_random = split == cfg.data.split
        self._rng = random.Random(cfg.train.seed)

    def __len__(self) -> int:
        return len(self.examples)

    def _paraphrased(self, idx: int) -> PackedExample:
        """X3: the example repacked with each node's text drawn from the teacher's or its paraphrases."""
        ex = self.examples[idx]
        rec_id = self.records[idx].get("id")
        p = self.cfg.data.paraphrase_prob
        override = {}
        for node in ex.nodes:
            options = self.paraphrases.get((rec_id, node.node_id))
            if options and self._rng.random() < p:
                override[node.node_id] = self._rng.choice(options)
        if not override:
            return ex
        packed = pack_record(self.records[idx], self.tokenizer, self.cfg, text_override=override)
        return ex if packed.dropped else packed  # a longer paraphrase that no longer fits: keep the teacher's

    def __getitem__(self, idx: int) -> PackedExample:
        ex = self._paraphrased(idx) if self.paraphrases else self.examples[idx]
        if not self.masked or not self.mask_targets[idx]:
            return ex
        targets = self.mask_targets[idx]
        rng = self._rng if self.mask_random else random.Random(idx)
        ctx = pack_context_row(self.tokenizer, self.cfg, ex, rng.choice(targets))
        return replace(ex, extra={**ex.extra, "ctx": ctx}) if ctx is not None else ex


def load_paraphrases(paths: list[str]) -> dict[tuple[str, str], list[str]]:
    """(record id, node id) -> paraphrases, pooled over ``paths``. Empty or truncated generations are skipped."""
    out: dict[tuple[str, str], list[str]] = {}
    for path in paths:
        with open(path) as handle:
            for line in handle:
                row = json.loads(line)
                text = (row.get("text") or "").strip()
                if not text or row.get("finish") == "length":
                    continue
                out.setdefault((row["id"], row["node_id"]), []).append(text)
    if not out:
        raise ValueError(f"no usable paraphrases in {paths}")
    return out


def _shuffled_texts(records: list[dict], cfg: ExperimentConfig) -> list[dict[str, str]]:
    """Permute description texts among same-level nodes across ``records`` (fixed seed)."""
    import random

    from code_jepa.data.tree import flatten_record

    per_record = [flatten_record(r, step_depth=cfg.hierarchy.step_depth) for r in records]
    slots: dict[str, list[tuple[int, str]]] = {}
    for i, nodes in enumerate(per_record):
        for n in nodes:
            slots.setdefault(n.level, []).append((i, n.node_id))
    out: list[dict[str, str]] = [{} for _ in records]
    rng = random.Random(cfg.data.shuffle_seed)
    texts = {(i, n.node_id): n.text for i, nodes in enumerate(per_record) for n in nodes}
    for level, keys in slots.items():
        pool = [texts[k] for k in keys]
        rng.shuffle(pool)
        for (i, nid), text in zip(keys, pool):
            out[i][nid] = text
    return out


def collate_packed(batch: list[PackedExample], pad_id: int) -> dict[str, torch.Tensor | list]:
    def pad_1d(seqs: list[list[int]], value: int) -> torch.Tensor:
        width = max(len(s) for s in seqs)
        out = torch.full((len(seqs), width), value, dtype=torch.long)
        for i, seq in enumerate(seqs):
            out[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        return out

    view_lens = [len(ex.view_input_ids) for ex in batch]
    max_t = max(view_lens)
    bsz = len(batch)
    view_mask = torch.full((bsz, 1, max_t, max_t), float("-inf"))
    for i, ex in enumerate(batch):
        t = len(ex.view_input_ids)
        view_mask[i, 0, :t, :t] = ex.view_mask
        for p in range(t, max_t):
            view_mask[i, 0, p, p] = 0.0

    max_nodes = max(len(ex.nodes) for ex in batch)
    node_pos = torch.full((bsz, max_nodes), -1, dtype=torch.long)
    pred_pos = torch.full((bsz, max_nodes), -1, dtype=torch.long)
    level_ids = torch.full((bsz, max_nodes), -1, dtype=torch.long)
    valid = torch.zeros((bsz, max_nodes), dtype=torch.bool)
    text_nodes = torch.zeros((bsz, max_nodes), dtype=torch.bool)  # valid and has a description
    level_to_id = {"step": 0, "unit": 1, "approach": 2, "intent": 3}
    for i, ex in enumerate(batch):
        n = len(ex.nodes)
        node_pos[i, :n] = torch.tensor(ex.node_seq_pos, dtype=torch.long)
        pred_pos[i, :n] = torch.tensor(ex.pred_seq_pos, dtype=torch.long)
        level_ids[i, :n] = torch.tensor([level_to_id[lv] for lv in ex.node_levels], dtype=torch.long)
        valid[i, :n] = True
        text_nodes[i, :n] = torch.tensor([bool(nd.text.strip()) for nd in ex.nodes], dtype=torch.bool)

    ctx_items = [(i, ex.extra["ctx"]) for i, ex in enumerate(batch) if ex.extra.get("ctx") is not None]
    ctx: dict[str, torch.Tensor] = {}
    if ctx_items:
        rows = [c for _, c in ctx_items]
        max_c = max(len(c.input_ids) for c in rows)
        ctx_mask = torch.full((len(rows), 1, max_c, max_c), float("-inf"))
        for j, c in enumerate(rows):
            t = len(c.input_ids)
            ctx_mask[j, 0, :t, :t] = c.mask
            for p in range(t, max_c):
                ctx_mask[j, 0, p, p] = 0.0
        ctx = {
            "ctx_input_ids": pad_1d([c.input_ids for c in rows], pad_id),
            "ctx_position_ids": pad_1d([c.position_ids for c in rows], 0),
            "ctx_attention_mask": ctx_mask,
            "ctx_pred_pos": torch.tensor([c.pred_pos for c in rows], dtype=torch.long),
            "ctx_batch_idx": torch.tensor([i for i, _ in ctx_items], dtype=torch.long),
            "ctx_target_node": torch.tensor([c.target_node_idx for c in rows], dtype=torch.long),
        }

    lm_ids = pad_1d([ex.lm_input_ids for ex in batch], pad_id)
    lm_labels = pad_1d([ex.lm_labels for ex in batch], -100)
    lm_attn = (lm_ids != pad_id).long()

    return {
        "view_input_ids": pad_1d([ex.view_input_ids for ex in batch], pad_id),
        "view_position_ids": pad_1d([ex.view_position_ids for ex in batch], 0),
        "view_attention_mask": view_mask,
        "node_pos": node_pos,
        "pred_pos": pred_pos,
        "level_ids": level_ids,
        "valid_nodes": valid,
        "text_nodes": text_nodes,
        "n_units": torch.tensor([ex.extra.get("n_units", -1) for ex in batch], dtype=torch.long),
        "lm_input_ids": lm_ids,
        "lm_labels": lm_labels,
        "lm_attention_mask": lm_attn,
        "record_ids": [ex.record_id for ex in batch],
        "warnings": [ex.warnings for ex in batch],
        **ctx,
    }
