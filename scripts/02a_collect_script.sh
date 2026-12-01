#!/usr/bin/env bash
# ==============================================================================
# Stage 2A: Collect Demonstrations via Scripted Expert + cuRobo Motion Planner
#
# Environments:
#   - 'single' mode runs directly inside $ISAAC_PYTHON (1 episode, quick test)
#   - 'batch'  mode runs orchestrator in .venv and spawns $ISAAC_PYTHON workers
# Entrypoint  : scripts/cli/collect_script.py
#
# Usage:
#   1) Run batch collection using the editable defaults below:
#        ./scripts/02a_collect_script.sh
#        GPUS=0,1 LIMIT=4 ./scripts/02a_collect_script.sh
#   2) Collect a single episode or pass custom CLI flags:
#        ./scripts/02a_collect_script.sh --help
#        ./scripts/02a_collect_script.sh single datasets/example_script.hdf5 --case red-right
#        ./scripts/02a_collect_script.sh batch --manifest datasets/red-right-example/layouts.json \
#          --output datasets/red-right-example --gpus 0,1
# ==============================================================================
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LEARNING_PYTHON="${VLA_PYTHON:-$ROOT/.venv/bin/python}"
source "$ROOT/scripts/_common.sh"
resolve_isaac_python

# --- Editable Default Parameters (used when invoked with 0 CLI arguments) ---
MANIFEST_PATH="${MANIFEST_PATH:-$ROOT/datasets/red-right-example/layouts.json}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/datasets/red-right-example}"
RECORDS_DIR="${RECORDS_DIR:-$ROOT/outputs/red-right-example/collection}"
SCENE_CONFIG="${SCENE_CONFIG:-$ROOT/configs/env/color_tray_sorting.json}"
COLLECTOR_CONFIG="${COLLECTOR_CONFIG:-$ROOT/configs/collectors/script.json}"
GPUS="${GPUS:-0}"
LIMIT="${LIMIT:-}"  # Optional integer cap on newly collected episodes

unset PYTHONHOME
export PYTHONPATH="$ROOT/src"
export PYTHONDONTWRITEBYTECODE=1

if [[ $# -gt 0 ]]; then
    if [[ "${1:-}" == "single" ]]; then
        exec "$ISAAC_PYTHON" -B "$ROOT/scripts/cli/collect_script.py" "$@"
    fi
    exec "$LEARNING_PYTHON" -B "$ROOT/scripts/cli/collect_script.py" "$@"
fi

extra_args=()
if [[ -n "$LIMIT" ]]; then
    extra_args+=(--limit "$LIMIT")
fi

exec "$LEARNING_PYTHON" -B "$ROOT/scripts/cli/collect_script.py" batch \
    --manifest "$MANIFEST_PATH" \
    --output "$OUTPUT_DIR" \
    --records "$RECORDS_DIR" \
    --scene "$SCENE_CONFIG" \
    --config "$COLLECTOR_CONFIG" \
    --gpus "$GPUS" \
    "${extra_args[@]}"
