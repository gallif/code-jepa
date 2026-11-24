import json
from pathlib import Path

from code_jepa.data.packer import pack_record, token_lines

FIXTURE = Path(__file__).resolve().parent / "fixtures/sample.jsonl"


def _record():
    return json.loads(FIXTURE.read_text().splitlines()[0])


def test_token_line_map_covers_all_lines(tokenizer):
    code = _record()["L4_code"]
    ids, line_of = token_lines(tokenizer, code)
    assert len(ids) == len(line_of)
    assert min(line_of) == 1
    assert max(line_of) == 23
    assert len(ids) > 23


def test_pack_node_and_pred_counts(tokenizer, cfg):
    packed = pack_record(_record(), tokenizer, cfg)
    assert not packed.dropped
    assert len(packed.nodes) == 14
    assert len(packed.node_seq_pos) == 14
    assert len(packed.pred_seq_pos) == 14
    assert packed.view_mask.shape[0] == len(packed.view_input_ids)
    assert (packed.view_mask.diag() == 0).all()


def test_tree_mask_step_sees_only_its_lines(tokenizer, cfg):
    record = _record()
    packed = pack_record(record, tokenizer, cfg)
    _, line_of = token_lines(tokenizer, record["L4_code"])
    n_code = packed.extra["n_code"]
    idx = next(i for i, n in enumerate(packed.nodes) if n.node_id == "u0.b4")
    row = packed.view_mask[packed.node_seq_pos[idx]]
    allowed = (row == 0).nonzero().flatten().tolist()
    code_allowed = [j for j in allowed if j < n_code]
    assert code_allowed
    assert all(line_of[j] in (8, 9) for j in code_allowed)


def test_unit_attends_to_its_step_tokens_not_other_unit(tokenizer, cfg):
    packed = pack_record(_record(), tokenizer, cfg)
    by_id = {n.node_id: i for i, n in enumerate(packed.nodes)}
    u0 = packed.node_seq_pos[by_id["u0"]]
    u1 = packed.node_seq_pos[by_id["u1"]]
    step_u0 = packed.node_seq_pos[by_id["u0.b0"]]
    step_u1 = packed.node_seq_pos[by_id["u1.b0"]]
    row = packed.view_mask[u0]
    assert row[step_u0].item() == 0
    assert row[step_u1].item() < 0
    assert packed.view_mask[packed.node_seq_pos[by_id["intent"]], u0].item() == 0
    assert packed.view_mask[packed.node_seq_pos[by_id["intent"]], u1].item() == 0
    assert packed.view_mask[packed.node_seq_pos[by_id["intent"]], step_u0].item() < 0


def test_flat_program_nodes_see_all_code(tokenizer, cfg):
    original = list(cfg.hierarchy.node_levels)
    cfg.hierarchy.node_levels = ["approach", "intent"]
    try:
        packed = pack_record(_record(), tokenizer, cfg)
        assert {n.level for n in packed.nodes} == {"approach", "intent"}
        n_code = packed.extra["n_code"]
        for pos in packed.node_seq_pos:
            row = packed.view_mask[pos, :n_code]
            assert (row == 0).all()
    finally:
        cfg.hierarchy.node_levels = original


def test_descriptions_are_block_diagonal(tokenizer, cfg):
    packed = pack_record(_record(), tokenizer, cfg)
    n_nodes = len(packed.nodes)
    first_pred = packed.pred_seq_pos[0]
    last_pred = packed.pred_seq_pos[-1]
    assert first_pred < last_pred
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                continue
            pi, pj = packed.pred_seq_pos[i], packed.pred_seq_pos[j]
            assert packed.view_mask[pi, packed.node_seq_pos[j]].item() < 0
            assert packed.view_mask[pi, pj].item() < 0


def _unit_row(packed, unit_id):
    by_id = {n.node_id: i for i, n in enumerate(packed.nodes)}
    i = by_id[unit_id]
    return packed.nodes[i], packed.view_mask[packed.node_seq_pos[i]], by_id


def _code_lines_seen(row, line_of, n_code):
    return {line_of[j] for j in (row[:n_code] == 0).nonzero().flatten().tolist()}


def _with_unit_tokens(cfg, mode, fn):
    old = cfg.hierarchy.unit_tokens
    cfg.hierarchy.unit_tokens = mode
    try:
        return fn()
    finally:
        cfg.hierarchy.unit_tokens = old


def test_unit_tokens_tree_is_default_and_reads_header_only(tokenizer, cfg):
    from code_jepa.data.tree import lines_in_span

    assert cfg.hierarchy.unit_tokens == "tree"
    record = _record()
    packed = pack_record(record, tokenizer, cfg)
    _, line_of = token_lines(tokenizer, record["L4_code"])
    unit, row, by_id = _unit_row(packed, "u0")
    seen = _code_lines_seen(row, line_of, packed.extra["n_code"])
    step_lines = set().union(*(lines_in_span(packed.nodes[by_id[c]].span) for c in unit.children_ids))
    assert seen and not (seen & step_lines)  # header lines only, never a step's lines


def test_unit_tokens_span_reads_whole_function_and_no_steps(tokenizer, cfg):
    from code_jepa.data.tree import lines_in_span

    record = _record()
    packed = _with_unit_tokens(cfg, "span", lambda: pack_record(record, tokenizer, cfg))
    _, line_of = token_lines(tokenizer, record["L4_code"])
    unit, row, by_id = _unit_row(packed, "u0")
    n_code = packed.extra["n_code"]
    span = lines_in_span(unit.span)
    lines_with_tokens = {line_of[j] for j in range(n_code)}
    assert _code_lines_seen(row, line_of, n_code) == span & lines_with_tokens
    for cid in unit.children_ids:
        assert row[packed.node_seq_pos[by_id[cid]]].item() < 0
    other = packed.node_seq_pos[by_id["u1"]]
    assert row[other].item() < 0


def test_unit_tokens_span_and_steps_reads_function_and_its_steps(tokenizer, cfg):
    from code_jepa.data.tree import lines_in_span

    record = _record()
    packed = _with_unit_tokens(cfg, "span_and_steps", lambda: pack_record(record, tokenizer, cfg))
    _, line_of = token_lines(tokenizer, record["L4_code"])
    unit, row, by_id = _unit_row(packed, "u0")
    n_code = packed.extra["n_code"]
    lines_with_tokens = {line_of[j] for j in range(n_code)}
    assert _code_lines_seen(row, line_of, n_code) == lines_in_span(unit.span) & lines_with_tokens
    assert unit.children_ids
    for cid in unit.children_ids:
        assert row[packed.node_seq_pos[by_id[cid]]].item() == 0
    assert row[packed.node_seq_pos[by_id["u1.b0"]]].item() < 0
    # steps and program tokens are unchanged by the unit mode
    base = pack_record(record, tokenizer, cfg)
    for i, n in enumerate(packed.nodes):
        if n.level != "unit":
            assert (packed.view_mask[packed.node_seq_pos[i]] == base.view_mask[base.node_seq_pos[i]]).all()


def test_unit_tokens_rejects_unknown_mode(tokenizer, cfg):
    import pytest

    with pytest.raises(ValueError, match="unit_tokens"):
        _with_unit_tokens(cfg, "everything", lambda: pack_record(_record(), tokenizer, cfg))
