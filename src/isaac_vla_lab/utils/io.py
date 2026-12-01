"""Deterministic JSON I/O, SHA-256 file digests, and pinned dependency checks.

Module Flow:
    [Config / Artifact Path]
        ├── sha256_file()          -> Compute streaming SHA-256 hex digest for provenance checks
        ├── read_json()            -> Parse UTF-8 JSON configuration or report files
        ├── write_json_atomic()    -> Write to sibling temp file + atomic POSIX rename (crash-safe)
        └── verify_source_revision() -> Enforce clean git state & exact commit/tree in third_party/
"""

from __future__ import annotations

import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any

# Repository root directory: /path/to/isaac-vla-lab
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]

# Pinned third-party dependency revisions required for reproducible trajectories and training
LEROBOT_COMMIT: str = "7e241bd630a3719a56157a497ce5d08f244784f1"
CUROBO_COMMIT: str = "8f04ce7d5cb35377120e7ab42800670f66284ac9"
CUROBO_TREE: str = "488794e8fe22250619c6876f05d4df592d74b8b2"


def sha256_file(path: str | Path) -> str:
    """Compute the SHA-256 hexadecimal digest of a file on disk.

    Args:
        path: Path to the target file (e.g., ``configs/env/color_tray_sorting.json``
            or a recorded ``.hdf5`` demonstration).

    Returns:
        64-character lowercase hexadecimal SHA-256 digest string.
    """
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: str | Path) -> Any:
    """Load and parse a UTF-8 JSON file.

    Args:
        path: Path to the JSON file (e.g., ``configs/train/smolvla.json``).

    Returns:
        Deserialized Python object (typically a ``dict`` or ``list``).
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json_atomic(path: str | Path, data: Any) -> None:
    """Serialize data as formatted JSON and publish it atomically.

    Writing to a temporary file in the same directory before invoking ``Path.replace``
    guarantees that readers never observe a truncated or partially written JSON report
    if a worker process is interrupted mid-write.

    Args:
        path: Destination JSON file path (e.g., ``outputs/eval/result.json``).
            Parent directories are created automatically if missing.
        data: JSON-serializable payload. ``NaN`` and ``Infinity`` values are rejected
            (``allow_nan=False``) to enforce strict numerical validity in reports.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    # Create the temporary file on the same filesystem so os.replace is atomic.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as stream:
        temp_path = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.close()
            temp_path.replace(target)
        finally:
            temp_path.unlink(missing_ok=True)


def verify_source_revision(package_name: str, required_commit: str) -> str:
    """Verify that an editable third-party dependency matches its pinned Git state.

    Args:
        package_name: Directory name under ``third_party/`` and importable Python
            module name (e.g., ``"lerobot"`` or ``"curobo"``).
        required_commit: Expected 40-character Git commit SHA. For ``"curobo"``, a local
            CUDA 13 patch commit is also accepted if its Git tree hash matches ``CUROBO_TREE``.

    Returns:
        The verified 40-character ``HEAD`` commit SHA currently checked out.

    Raises:
        RuntimeError: If the repository has uncommitted modifications, does not match
            the pinned commit/tree, or is imported from outside ``third_party/<package_name>``.
    """
    repo_dir = PROJECT_ROOT / "third_party" / package_name
    head_commit = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty_status = subprocess.check_output(
        ["git", "-C", str(repo_dir), "status", "--porcelain"], text=True
    ).strip()

    # A locally committed CUDA 13 patch on another machine produces the same tree SHA
    # even when commit timestamps/authors differ.
    equivalent_tree = False
    if package_name == "curobo":
        head_tree = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD^{tree}"], text=True
        ).strip()
        equivalent_tree = head_tree == CUROBO_TREE

    if (head_commit != required_commit and not equivalent_tree) or dirty_status:
        raise RuntimeError(
            f"Expected clean '{package_name}' checkout at {required_commit}; got {head_commit}"
        )

    spec = find_spec(package_name)
    if not spec or not spec.origin or not Path(spec.origin).resolve().is_relative_to(repo_dir):
        raise RuntimeError(
            f"Package '{package_name}' must be editable-installed from {repo_dir} "
            "in the active Python interpreter."
        )
    return head_commit
