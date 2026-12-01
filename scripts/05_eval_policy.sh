#!/usr/bin/env bash
# ==============================================================================
# Stage 5: Closed-Loop Dual-Process SmolVLA Policy Evaluation in Isaac Lab
#
# Environments:
#   - Policy server runs in .venv/bin/python on $POLICY_GPU
#   - Simulation rollout worker spawns in $ISAAC_PYTHON on $SIMULATION_GPU
# Entrypoint  : scripts/cli/eval_policy.py
#
# Usage:
#   1) Evaluate using the editable defaults below:
#        ./scripts/05_eval_policy.sh
#        LIMIT=1 ./scripts/05_eval_policy.sh
#   2) Pass explicit CLI flags directly to eval_policy.py:
#        ./scripts/05_eval_policy.sh --help
#        ./scripts/05_eval_policy.sh \
#          --test-manifest datasets/red-right-script-v1/layouts.json \
#          --episode test-red-001-red-right --limit 1 \
#          --checkpoint outputs/red-right-script-v1/training/smolvla_120ep_20k_steps/checkpoints/best/pretrained_model \
#          --output outputs/eval-single --policy-gpu 1 --simulation-gpu 0
# ==============================================================================
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LEARNING_PYTHON="${VLA_PYTHON:-$ROOT/.venv/bin/python}"
source "$ROOT/scripts/_common.sh"
resolve_isaac_python

# --- Editable Default Parameters (used when invoked with 0 CLI arguments) ---
TEST_MANIFEST="${TEST_MANIFEST:-$ROOT/datasets/red-right-script-v1/layouts.json}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$ROOT/outputs/red-right-script-v1/training/smolvla_120ep_20k_steps/checkpoints/best/pretrained_model}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/red-right-example/evaluation/smolvla_120ep_36test_chunk5}"
SCENE_CONFIG="${SCENE_CONFIG:-$ROOT/configs/env/color_tray_sorting.json}"
EVAL_CONFIG="${EVAL_CONFIG:-$ROOT/configs/eval/eval.json}"
EXECUTE_CHUNK_STEPS="${EXECUTE_CHUNK_STEPS:-5}"
POLICY_GPU="${POLICY_GPU:-1}"
SIMULATION_GPU="${SIMULATION_GPU:-0}"
LIMIT="${LIMIT:-}"

unset PYTHONHOME
export PYTHONPATH="$ROOT/src"
export PYTHONDONTWRITEBYTECODE=1

if [[ $# -gt 0 ]]; then
    exec "$LEARNING_PYTHON" -B "$ROOT/scripts/cli/eval_policy.py" "$@"
fi

extra_args=()
if [[ -n "$LIMIT" ]]; then
    extra_args+=(--limit "$LIMIT")
fi

exec "$LEARNING_PYTHON" -B "$ROOT/scripts/cli/eval_policy.py" \
    --test-manifest "$TEST_MANIFEST" \
    --checkpoint "$CHECKPOINT_DIR" \
    --output "$OUTPUT_DIR" \
    --scene "$SCENE_CONFIG" \
    --config "$EVAL_CONFIG" \
    --execute-chunk-steps "$EXECUTE_CHUNK_STEPS" \
    --policy-gpu "$POLICY_GPU" \
    --simulation-gpu "$SIMULATION_GPU" \
    "${extra_args[@]}"
