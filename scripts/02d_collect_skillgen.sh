#!/usr/bin/env bash
# ==============================================================================
# Stage 2C: Collect Demonstrations via Isaac Lab SkillGen + cuRobo Transitions
#
# Environments:
#   - 'single' mode runs directly inside $ISAAC_PYTHON
#   - 'batch'  mode runs orchestrator in .venv and spawns $ISAAC_PYTHON workers
# Entrypoint  : scripts/cli/collect_skillgen.py
#
# Usage:
#   1) Run batch SkillGen collection using editable defaults below:
#        ./scripts/02d_collect_skillgen.sh
#   2) Collect a single episode or pass custom CLI flags:
#        ./scripts/02d_collect_skillgen.sh --help
#        ./scripts/02d_collect_skillgen.sh single datasets/example_skillgen.hdf5 \
#          --seed-dataset datasets/seeds.hdf5 --case red-right
# ==============================================================================
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LEARNING_PYTHON="${VLA_PYTHON:-$ROOT/.venv/bin/python}"
source "$ROOT/scripts/_common.sh"
resolve_isaac_python

# --- Editable Default Parameters (used when invoked with 0 CLI arguments) ---
MANIFEST_PATH="${MANIFEST_PATH:-$ROOT/datasets/red-right-example/layouts.json}"
SEED_DATASET="${SEED_DATASET:-$ROOT/datasets/red-right-example/seeds.hdf5}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/datasets/red-right-skillgen}"
RECORDS_DIR="${RECORDS_DIR:-$ROOT/outputs/red-right-skillgen/collection}"
SCENE_CONFIG="${SCENE_CONFIG:-$ROOT/configs/env/color_tray_sorting.json}"
COLLECTOR_CONFIG="${COLLECTOR_CONFIG:-$ROOT/configs/collectors/skillgen.json}"
GPUS="${GPUS:-0}"
LIMIT="${LIMIT:-}"

unset PYTHONHOME
export PYTHONPATH="$ROOT/src"
export PYTHONDONTWRITEBYTECODE=1

if [[ $# -gt 0 ]]; then
    if [[ "${1:-}" == "single" ]]; then
        exec "$ISAAC_PYTHON" -B "$ROOT/scripts/cli/collect_skillgen.py" "$@"
    fi
    exec "$LEARNING_PYTHON" -B "$ROOT/scripts/cli/collect_skillgen.py" "$@"
fi

extra_args=()
if [[ -n "$LIMIT" ]]; then
    extra_args+=(--limit "$LIMIT")
fi

exec "$LEARNING_PYTHON" -B "$ROOT/scripts/cli/collect_skillgen.py" batch \
    --manifest "$MANIFEST_PATH" \
    --seed-dataset "$SEED_DATASET" \
    --output "$OUTPUT_DIR" \
    --records "$RECORDS_DIR" \
    --scene "$SCENE_CONFIG" \
    --config "$COLLECTOR_CONFIG" \
    --gpus "$GPUS" \
    "${extra_args[@]}"
