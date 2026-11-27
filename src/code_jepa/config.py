from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

LEVELS = ("step", "unit", "approach", "intent")

SPECIAL_NODE_TOKENS = {
    "step": "<step>",
    "unit": "<unit>",
    "approach": "<approach>",
    "intent": "<intent>",
}
SPECIAL_PRED_TOKENS = {
    "step": "<pred_step>",
    "unit": "<pred_unit>",
    "approach": "<pred_approach>",
    "intent": "<pred_intent>",
}


STOP_GRAD_SIDES = ("none", "text")


def resolve_stop_grad(view: "ViewObjective") -> str:
    """Return the side detached in the view loss: "none" or "text".

    The code-side node embeddings are what the method trains, so a setting that detaches them is an
    error, not a warning. That includes the legacy ``stop_grad_target: true`` with
    ``direction: text_to_code`` (the 2026-11-05..08 stopgrad / sgcode configs).
    """
    side = view.stop_grad
    if view.stop_grad_target:
        legacy = "text" if view.direction == "code_to_text" else "code"
        if side not in ("none", legacy):
            raise ValueError(
                f"view.stop_grad={side!r} conflicts with legacy stop_grad_target=true ({legacy!r})"
            )
        side = legacy
    if side not in STOP_GRAD_SIDES:
        raise ValueError(
            f"view stop-grad on {side!r} is not allowed: the code side is the trainee and must get "
            "view-loss gradient. Use view.stop_grad: none | text. (stop_grad_target=true with "
            "direction=text_to_code detaches code and is retired.)"
        )
    return side


def _merge(dst: dict, src: dict) -> dict:
    out = dict(dst)
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _update(obj, payload: dict[str, Any] | None):
    if not payload:
        return obj
    for key, value in payload.items():
        if not hasattr(obj, key):
            continue
        current = getattr(obj, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _update(current, value)
        else:
            setattr(obj, key, value)
    return obj


@dataclass
class BackboneConfig:
    name: str = "Qwen/Qwen2.5-Coder-0.5B"
    cache_dir: str | None = "models/hf"
    local_files_only: bool = False
    lora: bool = False
    dtype: str = "bf16"
    grad_checkpointing: bool = True
    attn_implementation: str = "eager"


@dataclass
class HierarchyConfig:
    node_levels: list[str] = field(default_factory=lambda: list(LEVELS))
    node_encoding: str = "tree_mask"
    step_depth: int = 2
    max_nodes: int = 96
    max_row_tokens: int = 3072
    # "tree": approach/intent tokens read the top-level unit tokens (E4). "all_code": they read every
    # code token, as in E2, while steps/units keep the tree mask (free-program-token control).
    # "units_and_code": both (hybrid: keeps the unit -> program link without the bottleneck).
    program_tokens: str = "tree"
    # "tree": unit tokens read their header lines (lines in no step) and their step tokens (E4 and the
    # released free / tree models). "span": they read every code token of their function. "span_and_steps":
    # every code token of their function and their step tokens (recipe v2, X1).
    unit_tokens: str = "tree"
    # "span": every node token reads its own span (default). "program": step/unit descriptions keep their
    # segments but target the program's approach token (same amount of text, no span grounding control).
    ground: str = "span"


@dataclass
class PredictorConfig:
    tokens_per_level: int = 1
    level_specific: bool = True


@dataclass
class LmObjective:
    weight: float = 1.0
    prompt: list[str] = field(default_factory=lambda: ["intent", "approach"])


@dataclass
class ViewObjective:
    weight: float = 0.5
    distance: str = "cosine"
    # Which side is detached in the view loss: "none" (default, as in LLM-JEPA / H-JEPA) or "text".
    # The code side is the trainee and is never detached; see resolve_stop_grad.
    stop_grad: str = "none"
    # Legacy (before 2026-11-10): detach whatever the view target is. Mapped by resolve_stop_grad;
    # with direction=text_to_code it would detach code and is rejected.
    stop_grad_target: bool = False
    direction: str = "text_to_code"
    levels: list[str] | None = None
    # "none" | "ema": subtract a running per-level, per-side mean (detached) from p and c before the
    # distance, so the loss cannot be lowered by aligning a shared offset direction.
    center: str = "none"
    center_momentum: float = 0.99
    # distance: "infonce" uses in-batch same-level negatives plus a FIFO bank of detached targets.
    temperature: float = 0.07
    infonce_bank: int = 256


@dataclass
class MaskedNodesObjective:
    """Code -> code JEPA (recipe v2, X2): predict a held-out unit's embedding from the rest of the program.

    For a program with >= ``min_units`` top-level units, one target unit u (a unit that contains no other
    top-level unit) is drawn per example: at random each time in training, fixed per example in eval. A
    second, *context* row holds the program's code with u's lines deleted (original position ids kept, so
    there is a gap where u was) and the node tokens of every node outside u. A ``<pred_unit>`` token at u's
    position reads the context row's unit / approach / intent tokens (``pred_reads: nodes``), or those plus
    every remaining code token (``nodes_and_code``). Its projection (text-side heads, as for the other
    predictor tokens) is pulled to u's code-side unit embedding from the normal row, with ``distance``.
    """

    enabled: bool = False
    # Only "unit" is implemented. The default is kept for older configs, which all have enabled: false.
    levels: list[str] = field(default_factory=lambda: ["step", "unit"])
    # Where u's target embedding comes from: "no_detach" (the online full row, trained by this loss; the
    # 2026-11-25 X2 run, which collapsed), "detach" (the online full row, stop-grad) or "ema" (an EMA copy of
    # backbone + heads run on the full row, as in I-JEPA; the re-wired X2).
    target: str = "no_detach"
    # EMA momentum, linear from the first value to the second over training (I-JEPA: 0.996 -> 1.0).
    ema_momentum: list[float] = field(default_factory=lambda: [0.996, 1.0])
    # "shared": the prediction goes through the unit projection head used for retrieval (2026-11-25 X2).
    # "separate": its own predictor head, so this loss does not reshape the retrieval head directly.
    predictor_head: str = "shared"
    weight: float = 0.5
    distance: str = "cosine"
    pred_reads: str = "nodes"
    min_units: int = 2
    # Apply SIGReg (at the unit level's weight) to the context predictions too.
    sigreg: bool = True


@dataclass
class SigregConfig:
    weight: float = 0.1
    num_proj: int = 1024
    knots: int = 17
    bank_size: int = 0
    # code | text | both | target (legacy). See model.SIGREG_SIDES.
    side: str = "code"
    # Optional per-level weights, e.g. {step: 0.1, unit: 0.1, approach: 0.3, intent: 0.3}. When set,
    # each level's SIGReg term is scaled by its own weight and ``weight`` is ignored; levels left out
    # get ``weight``.
    level_weights: dict[str, float] | None = None


@dataclass
class ObjectivesConfig:
    lm: LmObjective = field(default_factory=LmObjective)
    view: ViewObjective = field(default_factory=ViewObjective)
    chain: bool = False
    masked_nodes: MaskedNodesObjective = field(default_factory=MaskedNodesObjective)
    cross_solution: bool = False
    sigreg: SigregConfig = field(default_factory=SigregConfig)
    jepa_dropout: float = 0.5


@dataclass
class ProjectionConfig:
    dim: int = 256
    layers: int = 2
    # False = separate per-level heads for the code and text sides (ablation knob).
    shared: bool = True


@dataclass
class TrainConfig:
    lr_backbone: float = 1.0e-5
    lr_new_params: float = 5.0e-5
    epochs: int = 4
    batch_size: int = 1
    grad_accum: int = 8
    max_steps: int | None = None
    seed: int = 82
    output_dir: str = "runs/code_jepa"
    log_every: int = 10
    eval_every: int = 400
    save_every: int = 500
    num_workers: int = 0
    max_grad_norm: float = 1.0
    # Stop training if an eval metric falls below a floor, e.g. {metric: eval_erank_code_unit, min: 20,
    # after_step: 800}. Saves collapsed.pt (not last.pt), writes COLLAPSED in the output dir, and exits with code 3.
    collapse_guard: dict[str, Any] | None = None


@dataclass
class DataConfig:
    jsonl: str = ""
    split: str | None = "train"
    eval_split: str | None = "val"
    max_samples: int | None = None
    eval_max_samples: int | None = None
    # Control: permute description texts among same-level nodes of the TRAINING split (fixed seed).
    # Evaluation and the LM prompt always use the true texts.
    shuffle_descriptions: bool = False
    shuffle_seed: int = 0
    # Recipe v2, X3: JSONL files of description paraphrases, rows {"id", "node_id", "level", "text"} (record id and
    # node id as in the training file). In the TRAINING split, each time an example is drawn, every node that has
    # paraphrases gets one of them (uniformly) with probability paraphrase_prob, otherwise the teacher's text. The
    # view row only: the LM prompt and every other split keep the teacher's texts.
    paraphrases: list[str] = field(default_factory=list)
    paraphrase_prob: float = 0.5
    # Recipe v2, X3b: extra JSONL files of training records (e.g. CodeSearchNet-train docstring -> function
    # programs), added to the TRAINING split only. Nodes with empty text get no view loss (and no text-side SIGReg);
    # records with "no_lm": true get no LM loss.
    extra_train: list[str] = field(default_factory=list)


@dataclass
class ExperimentConfig:
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    hierarchy: HierarchyConfig = field(default_factory=HierarchyConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    objectives: ObjectivesConfig = field(default_factory=ObjectivesConfig)
    projection_head: ProjectionConfig = field(default_factory=ProjectionConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def load(cls, path: str | Path, overrides: dict[str, Any] | None = None) -> "ExperimentConfig":
        with open(path) as handle:
            raw = yaml.safe_load(handle) or {}
        if overrides:
            raw = _merge(raw, overrides)
        cfg = cls()
        _update(cfg, raw)
        return cfg

    def apply_dot_overrides(self, items: list[str]) -> "ExperimentConfig":
        for item in items:
            if "=" not in item:
                raise ValueError(f"override must be key=value, got {item!r}")
            key, text = item.split("=", 1)
            parts = key.split(".")
            obj = self
            for part in parts[:-1]:
                obj = getattr(obj, part)
            current = getattr(obj, parts[-1])
            setattr(obj, parts[-1], _coerce_override(text, current))
        return self


def _coerce_override(text: str, current):
    lowered = text.lower()
    if lowered in {"null", "none"}:
        return None
    if isinstance(current, bool):
        return lowered in {"1", "true", "yes"}
    if isinstance(current, list):
        return [part.strip() for part in text.split(",") if part.strip()]
    if isinstance(current, int) and not isinstance(current, bool):
        return int(float(text))
    if isinstance(current, float):
        return float(text)
    if "," in text:
        return [part.strip() for part in text.split(",") if part.strip()]
    try:
        if "." in text or "e" in lowered:
            return float(text)
        return int(text)
    except ValueError:
        return text
