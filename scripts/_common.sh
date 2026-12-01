#!/usr/bin/env bash
# Shared helper sourced by simulation stage launchers to locate $ISAAC_PYTHON automatically.

resolve_isaac_python() {
    export HEADLESS="${HEADLESS:-1}"
    if [[ -n "${ISAAC_PYTHON:-}" ]]; then
        ISAAC_PYTHON="${ISAAC_PYTHON/#\~/$HOME}"
        if [[ ! -x "$ISAAC_PYTHON" ]]; then
            echo "Error: ISAAC_PYTHON does not point to an executable interpreter: $ISAAC_PYTHON" >&2
            exit 1
        fi
        export ISAAC_PYTHON
        return 0
    fi

    local candidates=()
    if command -v conda >/dev/null 2>&1; then
        local conda_base
        conda_base="$(conda info --base 2>/dev/null || true)"
        if [[ -n "$conda_base" ]]; then
            candidates+=("$conda_base/envs/max-isaac/bin/python")
        fi
    fi
    candidates+=(
        "$HOME/miniforge3/envs/max-isaac/bin/python"
        "$HOME/mambaforge/envs/max-isaac/bin/python"
        "$HOME/miniconda3/envs/max-isaac/bin/python"
        "$HOME/anaconda3/envs/max-isaac/bin/python"
        "/opt/conda/envs/max-isaac/bin/python"
    )

    local candidate
    for candidate in "${candidates[@]}"; do
        if [[ -x "$candidate" ]]; then
            export ISAAC_PYTHON="$candidate"
            return 0
        fi
    done

    echo "Error: Could not find 'max-isaac' Conda environment. Export ISAAC_PYTHON=/path/to/isaac-env/bin/python." >&2
    exit 1
}
