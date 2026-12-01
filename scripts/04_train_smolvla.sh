#!/usr/bin/env bash
# ==============================================================================
# Stage 4: Prepare Leak-Free Workspace & Fine-Tune SmolVLA (Multi-GPU BF16)
#
# Environment : Project learning venv (.venv/bin/python)
# Entrypoint  : scripts/cli/train_smolvla.py
#
# Usage:
#   1) Run full prepare + training flow using editable defaults below:
#        ./scripts/04_train_smolvla.sh
#        GPUS=0,1 ./scripts/04_train_smolvla.sh
#   2) Invoke an explicit sub-operation ('prepare', 'command', or 'run'):
#        ./scripts/04_train_smolvla.sh --help
#        ./scripts/04_train_smolvla.sh prepare --dataset datasets/red-right-script-v1/lerobot \
#          --workspace outputs/demo/training/prepared_workspace_120ep
#        ./scripts/04_train_smolvla.sh command \
#          --workspace outputs/red-right-script-v1/training/prepared_workspace_120ep \
#          --output outputs/demo/training/smolvla_120ep_20k_steps --gpus 0,1
# ==============================================================================
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LEARNING_PYTHON="${VLA_PYTHON:-$ROOT/.venv/bin/python}"

# --- Editable Default Parameters (used when invoked with 0 CLI arguments) ---
DATASET_DIR="${DATASET_DIR:-$ROOT/datasets/red-right-example/lerobot}"
WORKSPACE_DIR="${WORKSPACE_DIR:-$ROOT/outputs/red-right-example/training/prepared_workspace_120ep}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/red-right-example/training/smolvla_120ep_20k_steps}"
TRAIN_CONFIG="${TRAIN_CONFIG:-$ROOT/configs/train/smolvla.json}"
GPUS="${GPUS:-0,1}"
DOWNLOAD_BASE="${DOWNLOAD_BASE:-0}"  # Set to 1 on first run if .cache/huggingface is empty

unset PYTHONHOME
export PYTHONPATH="$ROOT/src"
export PYTHONDONTWRITEBYTECODE=1

if [[ $# -gt 0 ]]; then
    exec "$LEARNING_PYTHON" -B "$ROOT/scripts/cli/train_smolvla.py" "$@"
fi

if [[ ! -d "$WORKSPACE_DIR" ]]; then
    prep_flags=()
    if [[ "$DOWNLOAD_BASE" == "1" ]]; then
        prep_flags+=(--download)
    fi
    "$LEARNING_PYTHON" -B "$ROOT/scripts/cli/train_smolvla.py" prepare \
        --dataset "$DATASET_DIR" \
        --workspace "$WORKSPACE_DIR" \
        --config "$TRAIN_CONFIG" \
        "${prep_flags[@]}"
fi

exec "$LEARNING_PYTHON" -B "$ROOT/scripts/cli/train_smolvla.py" run \
    --workspace "$WORKSPACE_DIR" \
    --output "$OUTPUT_DIR" \
    --config "$TRAIN_CONFIG" \
    --gpus "$GPUS"
