#!/usr/bin/env bash
# ==============================================================================
# Stage 2B-Prep: Annotate Scripted HDF5 Demos into Mimic / SkillGen Seed Dataset
#
# Environment : External Isaac Lab environment ($ISAAC_PYTHON)
# Entrypoint  : scripts/cli/annotate_seeds.py
#
# Usage:
#   1) Run with editable defaults below:
#        ./scripts/02b_annotate_seeds.sh
#   2) Pass explicit source HDF5 files and output seed path:
#        ./scripts/02b_annotate_seeds.sh --help
#        ./scripts/02b_annotate_seeds.sh datasets/seeds.hdf5 \
#          --sources datasets/example_script.hdf5
# ==============================================================================
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/_common.sh"
resolve_isaac_python

# --- Editable Default Parameters (used when invoked with 0 CLI arguments) ---
SEED_OUTPUT="${SEED_OUTPUT:-$ROOT/datasets/red-right-example/seeds.hdf5}"
SOURCE_DEMO="${SOURCE_DEMO:-$ROOT/datasets/red-right-script-v1/raw/train-red-001-red-right.hdf5}"
MIMIC_CONFIG="${MIMIC_CONFIG:-$ROOT/configs/collectors/mimic.json}"

unset PYTHONHOME
export PYTHONPATH="$ROOT/src"
export PYTHONDONTWRITEBYTECODE=1

if [[ $# -gt 0 ]]; then
    exec "$ISAAC_PYTHON" -B "$ROOT/scripts/cli/annotate_seeds.py" "$@"
fi

exec "$ISAAC_PYTHON" -B "$ROOT/scripts/cli/annotate_seeds.py" \
    "$SEED_OUTPUT" \
    --sources "$SOURCE_DEMO" \
    --config "$MIMIC_CONFIG"
