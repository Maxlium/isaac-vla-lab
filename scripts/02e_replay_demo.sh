#!/usr/bin/env bash
# ==============================================================================
# Stage 2E: Deterministically Replay & Verify a Native HDF5 Demonstration
#
# Environment : External Isaac Lab environment ($ISAAC_PYTHON)
# Entrypoint  : scripts/cli/replay_demo.py
#
# Usage:
#   1) Replay the default baseline episode (set HEADLESS=0 for GUI window):
#        ./scripts/02e_replay_demo.sh
#        HEADLESS=0 VIEW=wrist ./scripts/02e_replay_demo.sh
#   2) Replay a specific HDF5 file:
#        ./scripts/02e_replay_demo.sh --help
#        ./scripts/02e_replay_demo.sh datasets/example_script.hdf5 --view front
# ==============================================================================
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/_common.sh"
resolve_isaac_python

# --- Editable Default Parameters (used when invoked with 0 CLI arguments) ---
EPISODE_HDF5="${EPISODE_HDF5:-$ROOT/datasets/red-right-script-v1/raw/train-red-001-red-right.hdf5}"
VIEW="${VIEW:-front}"  # 'front' or 'wrist'

unset PYTHONHOME
export PYTHONPATH="$ROOT/src"
export PYTHONDONTWRITEBYTECODE=1

if [[ $# -gt 0 ]]; then
    exec "$ISAAC_PYTHON" -B "$ROOT/scripts/cli/replay_demo.py" "$@"
fi

exec "$ISAAC_PYTHON" -B "$ROOT/scripts/cli/replay_demo.py" \
    "$EPISODE_HDF5" \
    --view "$VIEW"
