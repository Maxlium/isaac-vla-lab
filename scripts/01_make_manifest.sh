#!/usr/bin/env bash
# ==============================================================================
# Stage 1: Generate Disjoint Initial-State Manifest (train / validation / test)
#
# Environment : Project learning venv (.venv/bin/python)
# Entrypoint  : scripts/cli/make_manifest.py
#
# Usage:
#   1) Run with the editable defaults below (or override via env vars):
#        ./scripts/01_make_manifest.sh
#        TASK=sorting_6tasks OUTPUT_MANIFEST=datasets/sorting-6tasks/layouts.json \
#          ./scripts/01_make_manifest.sh
#   2) Pass explicit CLI arguments directly to make_manifest.py:
#        ./scripts/01_make_manifest.sh --help
#        ./scripts/01_make_manifest.sh datasets/custom/layouts.json \
#          --task red_right --train 120 --validation 24 --test 36
# ==============================================================================
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LEARNING_PYTHON="${VLA_PYTHON:-$ROOT/.venv/bin/python}"

# --- Editable Default Parameters (used when invoked with 0 CLI arguments) ---
TASK="${TASK:-red_right}"  # 'red_right' (starter 1-task) or 'sorting_6tasks' (full 6-task)
SCENE_CONFIG="${SCENE_CONFIG:-$ROOT/configs/env/color_tray_sorting.json}"
OUTPUT_MANIFEST="${OUTPUT_MANIFEST:-$ROOT/datasets/red-right-example/layouts.json}"

unset PYTHONHOME
export PYTHONPATH="$ROOT/src"
export PYTHONDONTWRITEBYTECODE=1

if [[ $# -gt 0 ]]; then
    exec "$LEARNING_PYTHON" -B "$ROOT/scripts/cli/make_manifest.py" "$@"
fi

exec "$LEARNING_PYTHON" -B "$ROOT/scripts/cli/make_manifest.py" \
    "$OUTPUT_MANIFEST" \
    --task "$TASK" \
    --scene "$SCENE_CONFIG"
