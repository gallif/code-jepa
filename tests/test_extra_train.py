"""Recipe v2, X3b: extra training records (CodeSearchNet-train programs) with unit text only and no LM loss."""
import copy
import json
from pathlib import Path

import pytest
import torch

from code_jepa.data.dataset import HierarchicalJsonlDataset, collate_packed
from code_jepa.model import HierarchicalCodeJEPA, build_tiny_backbone

FIXTURE = Path(__file__).resolve().parent / "fixtures/sample.jsonl"


def _units(units):
    for u in units:
        yield u
        yield from _units(u.get("methods") or [])


def _blank_steps(steps):
    for s in steps or []:
        s["text"] = ""
        _blank_steps(s.get("children"))


@pytest.fixture()
def extra_file(tmp_path):
    rec = json.loads(FIXTURE.read_text().splitlines()[0])
    rec = copy.deepcopy(rec)
    rec.update(id="csntrain::x", L0_intent="", L1_approach="", split="train", no_lm=True)
    for u in _units(rec["L2_units"]):
        u["contract"] = ""
        u["responsibility"] = "Docstring of " + str(u.get("name"))
        _blank_steps(u.get("steps"))
    p = tmp_path / "extra.jsonl"
    p.write_text(json.dumps(rec) + "\n")
    return p


def _xcfg(cfg, path):
    c = copy.deepcopy(cfg)
    c.data.split = "train"
    c.data.extra_train = [str(path)]
    return c


def test_extra_records_join_training_split_only(cfg, tokenizer, extra_file):
    c = _xcfg(cfg, extra_file)
    n_base = len(HierarchicalJsonlDataset(FIXTURE, tokenizer, cfg, split=None).examples)
    tr = HierarchicalJsonlDataset(FIXTURE, tokenizer, c, split="train")
    assert "csntrain::x" in [ex.record_id for ex in tr.examples]
    other = HierarchicalJsonlDataset(FIXTURE, tokenizer, c, split=None)
    assert len(other.examples) == n_base and "csntrain::x" not in [ex.record_id for ex in other.examples]


def test_no_lm_record_has_no_lm_labels(cfg, tokenizer, extra_file):
    tr = HierarchicalJsonlDataset(FIXTURE, tokenizer, _xcfg(cfg, extra_file), split="train")
    ex = next(e for e in tr.examples if e.record_id == "csntrain::x")
    assert ex.lm_input_ids and all(t == -100 for t in ex.lm_labels)
    base = next(e for e in tr.examples if e.record_id != "csntrain::x")
    assert any(t != -100 for t in base.lm_labels)


def _model(c, tokenizer):
    m = HierarchicalCodeJEPA(c, tokenizer, backbone=build_tiny_backbone(len(tokenizer)))
    m.train()
    return m


def test_empty_text_nodes_get_no_view_loss(cfg, tokenizer, extra_file):
    c = _xcfg(cfg, extra_file)
    c.objectives.jepa_dropout = 0.0
    tr = HierarchicalJsonlDataset(FIXTURE, tokenizer, c, split="train")
    ex = next(e for e in tr.examples if e.record_id == "csntrain::x")
    batch = collate_packed([ex, ex], tokenizer.pad_token_id)
    assert batch["text_nodes"].sum() < batch["valid_nodes"].sum()
    has = batch["text_nodes"][batch["valid_nodes"]]
    lv = batch["level_ids"][batch["valid_nodes"]]
    assert has[lv == 1].all() and not has[lv != 1].any()  # units only
    losses = _model(c, tokenizer).compute_losses(batch)
    assert "view_unit" in losses and "view_step" not in losses and "view_intent" not in losses
    assert losses["lm"].item() == 0.0 and torch.isfinite(losses["total"])
    losses["total"].backward()


def test_teacher_records_unchanged(cfg, tokenizer):
    """Every node of the CodeContests fixture has text, so text_nodes == valid_nodes there."""
    ds = HierarchicalJsonlDataset(FIXTURE, tokenizer, cfg, split=None)
    batch = collate_packed([ds[0]], tokenizer.pad_token_id)
    assert torch.equal(batch["text_nodes"], batch["valid_nodes"])
