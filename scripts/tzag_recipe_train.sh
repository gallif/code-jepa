#!/usr/bin/env bash
# Recipe v2: train one config from the repo_recipe tree on tzag (repo/ and the released models stay untouched).
#   CUDA_VISIBLE_DEVICES=2 bash scripts/tzag_recipe_train.sh configs/tzag_recipe_x1_span_and_steps_s82.yaml
set -euo pipefail
TREE="$(cd "$(dirname "$0")/.." && pwd)"
source /mnt/storage/users/glifshitz/code-jepa/repo/scripts/tzag_env.sh
export PYTHONPATH="$TREE/src"
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to a free GPU}"
cfg="$1"; shift
out=$(python - "$cfg" <<'PY'
import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["train"]["output_dir"])
PY
)
mkdir -p "$out"
python -c "import code_jepa,sys; assert code_jepa.__file__.startswith('$TREE'), code_jepa.__file__"
exec python "$TREE/scripts/train.py" --config "$cfg" "$@" 2>&1 | tee -a "$out/train.log"
