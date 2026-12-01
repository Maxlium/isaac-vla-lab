"""Subprocess environment isolation and Omniverse runtime cache configuration.

Module Flow:
    [Parent Orchestrator (.venv Python)]
        ├── get_isaac_python()     -> Resolve ISAAC_PYTHON executable for Isaac Sim / Lab
        └── build_simulation_env() -> Sanitize env vars, pin CUDA_VISIBLE_DEVICES & HEADLESS
                │
                ▼
    [Child Simulation Worker (ISAAC_PYTHON)]
        └── configure_omniverse_runtime() -> Symlink shared HTTPS USD cache & isolate Warp/TMPDIR
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from .io import PROJECT_ROOT


def _probe_default_isaac_python() -> Path | None:
    """Locate ``envs/max-isaac/bin/python`` across Conda installations when ``ISAAC_PYTHON`` is unset.

    Returns:
        Absolute ``Path`` to a discovered ``max-isaac`` Python executable, or ``None`` if not found.
    """
    candidates: list[Path] = []
    conda_exe = shutil.which("conda")
    if conda_exe:
        proc = subprocess.run(
            [conda_exe, "info", "--base"], capture_output=True, text=True, check=False
        )
        if proc.returncode == 0 and proc.stdout.strip():
            candidates.append(Path(proc.stdout.strip()) / "envs" / "max-isaac" / "bin" / "python")

    home = Path.home()
    for prefix in (
        home / "miniforge3",
        home / "mambaforge",
        home / "miniconda3",
        home / "anaconda3",
        Path("/opt/conda"),
    ):
        candidates.append(prefix / "envs" / "max-isaac" / "bin" / "python")

    for candidate in candidates:
        if candidate.is_file():
            return candidate.absolute()
    return None


def get_isaac_python() -> Path:
    """Resolve the Python interpreter path for the external Isaac Sim / Isaac Lab environment.

    Uses ``$ISAAC_PYTHON`` when set, falling back automatically to ``max-isaac`` under standard
    Conda / Miniforge installations so newly opened terminals work out of the box.

    Returns:
        Absolute ``Path`` to the ``ISAAC_PYTHON`` executable.

    Raises:
        RuntimeError: If ``ISAAC_PYTHON`` points to a missing file or cannot be auto-discovered.
    """
    raw_value = os.environ.get("ISAAC_PYTHON")
    if raw_value:
        interpreter = Path(raw_value).expanduser().absolute()
        if not interpreter.is_file():
            raise RuntimeError(
                f"ISAAC_PYTHON does not point to an existing executable: {interpreter}"
            )
        return interpreter

    discovered = _probe_default_isaac_python()
    if discovered is not None:
        return discovered

    raise RuntimeError(
        "Environment variable ISAAC_PYTHON is not set and 'max-isaac' Conda env was not found. "
        "Export ISAAC_PYTHON=/path/to/isaac-env/bin/python before running simulation stages."
    )


def build_simulation_env(gpu: str | int, headless: bool = True) -> dict[str, str]:
    """Construct a clean environment dictionary for spawning an Isaac Lab worker subprocess.

    Strips host ``PYTHONHOME`` and ``LD_LIBRARY_PATH`` overrides so the learning virtual
    environment does not leak incompatible shared libraries into Omniverse Kit.

    Args:
        gpu: Physical GPU index or UUID exposed to the worker via ``CUDA_VISIBLE_DEVICES``
            (e.g., ``0`` or ``"1"``). Inside the worker, this GPU appears as ``cuda:0``.
        headless: Whether to run Omniverse Kit without a GUI window. Defaults to ``True``.

    Returns:
        Environment variable mapping ready to pass to ``subprocess.run`` or ``subprocess.Popen``.

    Raises:
        RuntimeError: If ``OMNI_KIT_ACCEPT_EULA=YES`` has not been set for non-interactive workers.
    """
    env = os.environ.copy()
    if env.get("OMNI_KIT_ACCEPT_EULA", "").upper() != "YES":
        raise RuntimeError(
            "Omniverse Kit requires EULA acceptance for background simulation workers. "
            "Export OMNI_KIT_ACCEPT_EULA=YES (or prefix the command with OMNI_KIT_ACCEPT_EULA=YES)."
        )
    for conflicting_var in ("PYTHONHOME", "LD_LIBRARY_PATH"):
        env.pop(conflicting_var, None)

    env.update(
        PYTHONPATH=str(PROJECT_ROOT / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        CUDA_VISIBLE_DEVICES=str(gpu),
        HEADLESS=str(int(headless)),
        LIVESTREAM="0",
    )
    return env


def configure_omniverse_runtime(runtime_dir: Path) -> None:
    """Redirect Omniverse temporary directories and link the shared HTTPS USD asset cache.

    Omniverse resolves remote USD references (such as the UR5e robot asset) into
    ``$TMPDIR/https``. Symlinking ``runtime_dir/https`` to the persistent repository cache
    avoids re-downloading robot assets on every isolated worker invocation while keeping
    per-process Warp kernel caches and temporary files isolated.

    Args:
        runtime_dir: Newly created temporary directory dedicated to the current simulation worker.
    """
    shared_https_cache = PROJECT_ROOT / ".cache" / "ur-robotiq-preview" / "https"
    shared_https_cache.mkdir(parents=True, exist_ok=True)

    https_link = runtime_dir / "https"
    if not https_link.exists():
        https_link.symlink_to(shared_https_cache, target_is_directory=True)

    os.environ["TMPDIR"] = tempfile.tempdir = str(runtime_dir)
    os.environ["WARP_CACHE_PATH"] = str(runtime_dir / "warp")
