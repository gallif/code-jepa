"""Recipe v2, X2: code -> code JEPA with one held-out top-level unit."""
import copy
import json
from pathlib import Path

import pytest
import torch

from code_jepa.data.dataset import HierarchicalJsonlDataset, collate_packed
from code_jepa.data.packer import masked_unit_targets, pack_context_row, pack_record, token_lines
from code_jepa.model import HierarchicalCodeJEPA, build_tiny_backbone

FIXTURE = Path(__file__).resolve().parent / "fixtures/sample.jsonl"


def _record():
    return json.loads(FIXTURE.read_text().splitlines()[0])


@pytest.fixture()
def mcfg(cfg):
    c = copy.deepcopy(cfg)
    c.hierarchy.program_tokens = "all_code"
    c.hierarchy.unit_tokens = "span_and_steps"
    c.objectives.masked_nodes.enabled = True
    c.objectives.masked_nodes.levels = ["unit"]
    return c


def test_targets_skip_units_that_contain_another_unit(mcfg, tokenizer):
    rec = _record()
    nodes = pack_record(rec, tokenizer, mcfg).nodes
    assert sorted(masked_unit_targets(nodes)) == ["u0", "u1"]
    rec["L2_units"][1]["span"] = [1, 23]  # main spans the file and contains calc
    nodes = pack_record(rec, tokenizer, mcfg).nodes
    assert masked_unit_targets(nodes) == ["u0"]
    assert masked_unit_targets(nodes, min_units=3) == []


def test_context_row_deletes_target_lines_and_subtree(mcfg, tokenizer):
    rec = _record()
    full = pack_record(rec, tokenizer, mcfg)
    ctx = pack_context_row(tokenizer, mcfg, full, "u0")
    ids, line_of = token_lines(tokenizer, rec["L4_code"])
    kept = [i for i, ln in enumerate(line_of) if ln > 18]
    n_kept = len(kept)
    assert ctx.input_ids[:n_kept] == [ids[i] for i in kept]
    assert ctx.position_ids[:n_kept] == kept  # original positions, gap where u0 was
    # node tokens: u1, its 2 steps, approach, intent; none of u0's subtree; then <pred_unit>
    unit_tok = tokenizer.convert_tokens_to_ids("<unit>")
    step_tok = tokenizer.convert_tokens_to_ids("<step>")
    node_part = ctx.input_ids[n_kept:-1]
    assert node_part.count(unit_tok) == 1 and node_part.count(step_tok) == 2 and len(node_part) == 5
    assert ctx.input_ids[ctx.pred_pos] == tokenizer.convert_tokens_to_ids("<pred_unit>")
    assert ctx.pred_pos == len(ctx.input_ids) - 1
    assert ctx.position_ids[ctx.pred_pos] == max(i for i, ln in enumerate(line_of) if ln <= 18)
    assert full.nodes[ctx.target_node_idx].node_id == "u0"


def test_pred_token_reads_only_unit_and_program_tokens(mcfg, tokenizer):
    full = pack_record(_record(), tokenizer, mcfg)
    ctx = pack_context_row(tokenizer, mcfg, full, "u0")
    row = ctx.mask[ctx.pred_pos]
    seen = (row == 0).nonzero().flatten().tolist()
    kinds = sorted(tokenizer.convert_ids_to_tokens([ctx.input_ids[j] for j in seen]))
    assert kinds == ["<approach>", "<intent>", "<pred_unit>", "<unit>"]

    mcfg.objectives.masked_nodes.pred_reads = "nodes_and_code"
    ctx2 = pack_context_row(tokenizer, mcfg, full, "u0")
    n_kept = len(ctx2.input_ids) - 6
    assert (ctx2.mask[ctx2.pred_pos, :n_kept] == 0).all()


def test_context_code_is_causal_and_units_read_remaining_span(mcfg, tokenizer):
    full = pack_record(_record(), tokenizer, mcfg)
    ctx = pack_context_row(tokenizer, mcfg, full, "u1")  # hold out main, keep calc
    _, line_of = token_lines(tokenizer, full.code)
    n_kept = sum(1 for ln in line_of if ln <= 18)
    code_block = ctx.mask[:n_kept, :n_kept]
    assert torch.equal(code_block == 0, torch.ones(n_kept, n_kept, dtype=torch.bool).tril())
    unit_pos = ctx.input_ids.index(tokenizer.convert_tokens_to_ids("<unit>"))
    assert (ctx.mask[unit_pos, :n_kept] == 0).all()  # span_and_steps: calc's unit reads all its code


def _model_and_batch(c, tokenizer, train=True):
    model = HierarchicalCodeJEPA(c, tokenizer, backbone=build_tiny_backbone(len(tokenizer)))
    model.train(train)
    split = c.data.split if train else None
    ds = HierarchicalJsonlDataset(FIXTURE, tokenizer, c, split=split)
    batch = collate_packed([ds[0], ds[0]], tokenizer.pad_token_id)
    return model, ds, batch


def test_masked_loss_finite_and_trains_both_sides(mcfg, tokenizer):
    mcfg.objectives.lm.weight = 0.0
    mcfg.objectives.view.weight = 0.0
    mcfg.objectives.sigreg.weight = 0.0
    mcfg.objectives.jepa_dropout = 0.0
    mcfg.data.split = None
    model, _, batch = _model_and_batch(mcfg, tokenizer)
    assert batch["ctx_input_ids"].shape[0] == 2
    losses = model.compute_losses(batch)
    assert torch.isfinite(losses["masked"])
    assert losses["total"].item() == pytest.approx(0.5 * losses["masked"].item(), rel=1e-5)
    losses["total"].backward()
    grad = lambda m: sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None)
    assert grad(model.heads["unit"]) > 0  # target side gets gradient (no_detach)

    mcfg.objectives.masked_nodes.target = "detach"
    model, _, batch = _model_and_batch(mcfg, tokenizer)
    model.compute_losses(batch)["total"].backward()
    assert grad(model.heads["unit"]) > 0  # shared heads: the prediction still goes through heads["unit"]
    assert grad(model.backbone) > 0


def test_eval_target_is_fixed_and_levels_validated(mcfg, tokenizer):
    ds = HierarchicalJsonlDataset(FIXTURE, tokenizer, mcfg, split=None)
    mcfg_eval = copy.deepcopy(mcfg)
    mcfg_eval.data.split = "train"  # so split=None is "not the training split"
    ds = HierarchicalJsonlDataset(FIXTURE, tokenizer, mcfg_eval, split=None)
    picks = {ds[0].extra["ctx"].target_id for _ in range(10)}
    assert len(picks) == 1
    bad = copy.deepcopy(mcfg)
    bad.objectives.masked_nodes.levels = ["step", "unit"]
    with pytest.raises(ValueError):
        HierarchicalJsonlDataset(FIXTURE, tokenizer, bad, split=None)


def test_disabled_masked_nodes_leaves_batches_unchanged(cfg, tokenizer):
    ds = HierarchicalJsonlDataset(FIXTURE, tokenizer, cfg, split=None)
    batch = collate_packed([ds[0]], tokenizer.pad_token_id)
    assert "ctx_input_ids" not in batch
