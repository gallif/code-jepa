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


# Re-wired X2 (2026-11-26): EMA target encoder, separate predictor head, collapse guard.
def _ema_cfg(mcfg):
    mcfg.objectives.lm.weight = 0.0
    mcfg.objectives.view.weight = 0.0
    mcfg.objectives.sigreg.weight = 0.0
    mcfg.objectives.jepa_dropout = 0.0
    mcfg.data.split = None
    mcfg.objectives.masked_nodes.target = "ema"
    mcfg.objectives.masked_nodes.predictor_head = "separate"
    return mcfg


def test_ema_target_has_no_gradient_and_starts_equal_to_online(mcfg, tokenizer):
    c = _ema_cfg(mcfg)
    model, _, batch = _model_and_batch(c, tokenizer)
    with pytest.raises(RuntimeError):
        model.compute_losses(batch)
    model.init_ema()
    assert not any(k.startswith("_ema") for k in model.state_dict())
    assert any(k.startswith("masked_head.") for k in model.state_dict())
    _, target = model.masked_unit_forward(batch, None)
    assert not target.requires_grad
    code, _ = model.view_embeddings(batch)
    online = code[batch["ctx_batch_idx"], batch["ctx_target_node"]]
    assert torch.allclose(target, online.float(), atol=1e-4)  # EMA starts as a copy

    model.compute_losses(batch)["total"].backward()
    grad = lambda m: sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None)
    assert grad(model.masked_head) > 0 and grad(model.backbone) > 0
    assert grad(model.heads["unit"]) == 0  # the retrieval head is untouched by this loss
    assert all(p.grad is None for p in model._ema.parameters())


def test_update_ema_moves_toward_online(mcfg, tokenizer):
    model, _, _ = _model_and_batch(_ema_cfg(mcfg), tokenizer)
    model.init_ema()
    p_o = next(model.heads["unit"].parameters())
    p_t = next(model._ema["heads"]["unit"].parameters())
    before = p_t.detach().clone()
    with torch.no_grad():
        p_o.add_(1.0)
    model.update_ema(0.9)
    assert torch.allclose(p_t, before + 0.1, atol=1e-5)
    model.update_ema(1.0)
    assert torch.allclose(p_t, before + 0.1, atol=1e-5)


def test_bad_predictor_head_rejected(mcfg, tokenizer):
    mcfg.objectives.masked_nodes.predictor_head = "mlp"
    with pytest.raises(ValueError):
        HierarchicalCodeJEPA(mcfg, tokenizer, backbone=build_tiny_backbone(len(tokenizer)))


def _train_module():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts/train.py"
    spec = importlib.util.spec_from_file_location("train_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_collapse_guard_and_momentum_schedule(mcfg):
    train = _train_module()
    mcfg.train.collapse_guard = {"metric": "eval_erank_code_unit", "min": 20, "after_step": 800}
    assert train.collapsed(mcfg, {"eval_erank_code_unit": 5.0}, 400) is None  # too early
    assert train.collapsed(mcfg, {"eval_erank_code_unit": 25.0}, 800) is None
    assert "collapse guard" in train.collapsed(mcfg, {"eval_erank_code_unit": 10.0}, 800)
    mcfg.train.collapse_guard = None
    assert train.collapsed(mcfg, {"eval_erank_code_unit": 1.0}, 5000) is None
    assert train.ema_momentum(mcfg, 0, 100) == pytest.approx(0.996)
    assert train.ema_momentum(mcfg, 50, 100) == pytest.approx(0.998)
    assert train.ema_momentum(mcfg, 100, 100) == pytest.approx(1.0)
