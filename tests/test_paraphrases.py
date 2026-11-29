"""Recipe v2, X3: description paraphrases sampled per access in the training split."""
import copy
import json
from pathlib import Path

import pytest

from code_jepa.data.dataset import HierarchicalJsonlDataset, load_paraphrases

FIXTURE = Path(__file__).resolve().parent / "fixtures/sample.jsonl"
REC_ID = "sample/calc_main/s0"
PARA = "ZZQX paraphrased description for this node"


@pytest.fixture()
def para_file(tmp_path, cfg, tokenizer):
    ds = HierarchicalJsonlDataset(FIXTURE, tokenizer, cfg, split=None)
    rows = [{"id": REC_ID, "node_id": n.node_id, "level": n.level, "text": PARA, "finish": "stop"}
            for n in ds.examples[0].nodes]
    rows.append({"id": REC_ID, "node_id": rows[0]["node_id"], "level": "x", "text": "", "finish": "stop"})
    rows.append({"id": REC_ID, "node_id": rows[0]["node_id"], "level": "x", "text": "cut off", "finish": "length"})
    p = tmp_path / "para.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p, len(ds.examples[0].nodes)


def _pcfg(cfg, path, prob):
    c = copy.deepcopy(cfg)
    c.data.split = "train"
    c.data.paraphrases = [str(path)]
    c.data.paraphrase_prob = prob
    return c


def _has_para(ex, tokenizer):
    return PARA in tokenizer.decode(ex.view_input_ids)


def test_load_skips_empty_and_truncated(para_file):
    path, n_nodes = para_file
    table = load_paraphrases([str(path)])
    assert len(table) == n_nodes and all(v == [PARA] for v in table.values())


def test_prob_one_replaces_every_text_in_view_row_only(cfg, tokenizer, para_file):
    path, _ = para_file
    c = _pcfg(cfg, path, 1.0)
    ds = HierarchicalJsonlDataset(FIXTURE, tokenizer, c, split="train")
    ex, base = ds[0], ds.examples[0]
    assert _has_para(ex, tokenizer) and not _has_para(base, tokenizer)
    assert ex.lm_input_ids == base.lm_input_ids  # the LM prompt keeps the teacher's intent / approach
    assert [n.text for n in ex.nodes] == [PARA] * len(ex.nodes)
    assert [n.node_id for n in ex.nodes] == [n.node_id for n in base.nodes]


def test_prob_zero_and_other_splits_keep_teacher_text(cfg, tokenizer, para_file):
    path, _ = para_file
    ds = HierarchicalJsonlDataset(FIXTURE, tokenizer, _pcfg(cfg, path, 0.0), split="train")
    assert not _has_para(ds[0], tokenizer)
    ev = HierarchicalJsonlDataset(FIXTURE, tokenizer, _pcfg(cfg, path, 1.0), split=None)
    assert not ev.paraphrases and not _has_para(ev[0], tokenizer)


def test_prob_half_mixes_per_node(cfg, tokenizer, para_file):
    path, n_nodes = para_file
    ds = HierarchicalJsonlDataset(FIXTURE, tokenizer, _pcfg(cfg, path, 0.5), split="train")
    counts = {sum(n.text == PARA for n in ds[0].nodes) for _ in range(40)}
    assert len(counts) > 2 and max(counts) <= n_nodes


def test_conflicts_rejected(cfg, tokenizer, para_file):
    path, _ = para_file
    c = _pcfg(cfg, path, 0.5)
    c.data.shuffle_descriptions = True
    with pytest.raises(ValueError):
        HierarchicalJsonlDataset(FIXTURE, tokenizer, c, split="train")
    c = _pcfg(cfg, path, 1.5)
    with pytest.raises(ValueError):
        HierarchicalJsonlDataset(FIXTURE, tokenizer, c, split="train")
