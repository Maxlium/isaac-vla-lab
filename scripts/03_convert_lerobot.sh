#!/usr/bin/env bash
# ==============================================================================
# Stage 3: Audit Native HDF5 Episodes & Export LeRobot v3 Dataset (10 fps H.264)
#
# Environment : Project learning venv (.venv/bin/python)
# Entrypoint  : scripts/cli/convert_lerobot.py
#
# Usage:
#   1) Convert using the editable defaults below:
#        ./scripts/03_convert_lerobot.sh
#   2) Audit-only or convert a custom raw HDF5 directory:
#        ./scripts/03_convert_lerobot.sh --help
#        ./scripts/03_convert_lerobot.sh --raw datasets/red-right-script-v1/raw --audit-only
#        ./scripts/03_convert_lerobot.sh --raw datasets/my_run/raw --output datasets/my_run/lerobot
# ==============================================================================
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LEARNING_PYTHON="${VLA_PYTHON:-$ROOT/.venv/bin/python}"

# --- Editable Default Parameters (used when invoked with 0 CLI arguments) ---
RAW_DIR="${RAW_DIR:-$ROOT/datasets/red-right-example/raw}"
LEROBOT_OUTPUT_DIR="${LEROBOT_OUTPUT_DIR:-$ROOT/datasets/red-right-example/lerobot}"

unset PYTHONHOME
export PYTHONPATH="$ROOT/src"
export PYTHONDONTWRITEBYTECODE=1

if [[ $# -gt 0 ]]; then
    exec "$LEARNING_PYTHON" -B "$ROOT/scripts/cli/convert_lerobot.py" "$@"
fi

exec "$LEARNING_PYTHON" -B "$ROOT/scripts/cli/convert_lerobot.py" \
    --raw "$RAW_DIR" \
    --output "$LEROBOT_OUTPUT_DIR"
