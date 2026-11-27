"""Recipe v2, objective screen O4: two predictor tokens per node; the readout is the last one."""
import copy
from pathlib import Path

import torch

from code_jepa.data.dataset import HierarchicalJsonlDataset, collate_packed
from code_jepa.model import HierarchicalCodeJEPA, build_tiny_backbone

FIXTURE = Path(__file__).resolve().parent / "fixtures/sample.jsonl"


def test_two_predictor_tokens_train_and_read_last(cfg, tokenizer):
    c = copy.deepcopy(cfg)
    c.predictor.tokens_per_level = 2
    c.objectives.jepa_dropout = 0.0
    ex1 = HierarchicalJsonlDataset(FIXTURE, tokenizer, cfg, split=None)[0]
    ex2 = HierarchicalJsonlDataset(FIXTURE, tokenizer, c, split=None)[0]
    assert len(ex2.view_input_ids) == len(ex1.view_input_ids) + len(ex1.nodes)
    ids = ex2.view_input_ids
    for p in ex2.pred_seq_pos:
        assert ids[p] == ids[p - 1]  # the readout is the second of two identical predictor tokens
    m = HierarchicalCodeJEPA(c, tokenizer, backbone=build_tiny_backbone(len(tokenizer)))
    m.train()
    losses = m.compute_losses(collate_packed([ex2, ex2], tokenizer.pad_token_id))
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
