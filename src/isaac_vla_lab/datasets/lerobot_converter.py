"""Task-agnostic native HDF5 demonstration auditor and LeRobot v3 dataset exporter.

Conversion Pipeline:
    1. audit_native_hdf5_episodes()
        ├── Verify episode success == True & valid split ('train' or 'validation')
        ├── Hash initial_state arrays -> assert zero physical snapshot overlap across splits
        ├── Validate task instruction grammar via registered BaseTask
        └── Verify T actions [T,7], T+1 states [T+1,7], 10 Hz timestamps & non-blank RGBs
    2. write_lerobot_split()
        ├── Pair pre-action observation o[t] with expert action a[t] for t = 0 .. T-1
        │   (terminal o[T] and ground-truth auxiliary/* stay in native HDF5 only)
        ├── Encode 10 fps H.264 RGB streams (CRF 18, GOP 2) via TorchCodec
        └── Re-open written LeRobotDataset -> assert exact numerical & RGB decode fidelity
"""

from __future__ import annotations

from collections.abc import Iterable
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

import h5py
import numpy as np

from ..tasks.registry import get_task
from ..utils.io import (
    LEROBOT_COMMIT,
    PROJECT_ROOT,
    sha256_file,
    verify_source_revision,
    write_json_atomic,
)

CAMERAS: tuple[str, str] = ("front", "wrist")


def compute_initial_state_fingerprint(initial_state_group: h5py.Group) -> str:
    """Hash all dataset names, shapes, and byte contents inside ``initial_state``.

    Detects identical physical starting snapshots even if group IDs or filenames were renamed.

    Args:
        initial_state_group: Open ``h5py.Group`` at ``file["initial_state"]``.

    Returns:
        64-character SHA-256 hex digest of the initial physical state.
    """
    digest = hashlib.sha256()

    def _visit(rel_name: str, obj: Any) -> None:
        if isinstance(obj, h5py.Dataset):
            digest.update(rel_name.encode("utf-8"))
            digest.update(str(obj.shape).encode("utf-8"))
            digest.update(obj[()].tobytes())

    initial_state_group.visititems(_visit)
    return digest.hexdigest()


def audit_native_hdf5_episodes(
    hdf5_paths: Iterable[Path],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Validate native HDF5 episodes against the VLA data contract and split isolation rules.

    Args:
        hdf5_paths: Sorted iterable of ``.hdf5`` demonstration files under ``raw/``.

    Returns:
        Tuple ``(splits_dict, shared_contract)`` where ``splits_dict`` maps ``"train"`` and
        ``"validation"`` to episode provenance lists and ``shared_contract`` holds verified
        joint names and camera calibration dicts.
    """
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    seen_groups: dict[str, tuple[str, str]] = {}
    snapshot_owners: dict[str, str] = {}
    shared_contract: dict[str, Any] | None = None

    for path in hdf5_paths:
        with h5py.File(path, "r") as file:
            split = str(file.attrs["split"])
            if split not in splits:
                raise ValueError(f"{path}: expected 'train' or 'validation' split, got {split!r}")
            if not file.attrs["success"]:
                raise ValueError(f"{path}: episode has success=False")

            group_id = str(file.attrs["initial_condition_id"])
            snapshot_hash = compute_initial_state_fingerprint(file["initial_state"])
            if seen_groups.setdefault(group_id, (split, snapshot_hash)) != (split, snapshot_hash):
                raise ValueError(f"{path}: inconsistent physical snapshot or split for '{group_id}'")
            if snapshot_owners.setdefault(snapshot_hash, split) != split:
                raise ValueError(
                    f"{path}: identical physical initial state already belongs to another split"
                )

            settings = json.loads(file.attrs["task_settings"])
            instruction = str(file.attrs["language"])
            get_task(settings).parse_instruction(instruction)

            ep_contract = {
                "state_names": json.loads(file.attrs["robot_state_layout"]),
                "action_names": json.loads(file.attrs["action_layout"]),
                "cameras": {cam: settings[f"{cam}_camera"] for cam in CAMERAS},
            }
            if shared_contract is None:
                shared_contract = ep_contract
            elif ep_contract != shared_contract:
                raise ValueError(f"{path}: camera calibration or joint layout differs from cohort")

            actions = file["actions"][:]
            states = file["observations/robot_state"][:]
            num_steps = len(actions)
            if (
                num_steps == 0
                or actions.shape != (num_steps, 7)
                or states.shape != (num_steps + 1, 7)
            ):
                raise ValueError(f"{path}: expected T x 7 actions and (T+1) x 7 robot states")
            if (
                not np.isfinite(actions).all()
                or not np.isfinite(states).all()
                or not np.isin(actions[:, -1], [-1.0, 1.0]).all()
            ):
                raise ValueError(f"{path}: non-finite joint values or non-binary gripper commands")

            if (
                not np.isclose(file.attrs["control_dt_s"], 0.1, atol=1e-8, rtol=0.0)
                or not np.allclose(
                    file["observations/time_s"][:], np.arange(num_steps + 1) * 0.1, atol=1e-8, rtol=0.0
                )
                or not np.all(np.diff(file["observations/physics_step"][:]) == 10)
            ):
                raise ValueError(f"{path}: violated 10 Hz timestamp or 10-substep physics alignment")

            for cam in CAMERAS:
                rgb_ds = file[f"observations/rgb_{cam}"]
                frame_ids = file[f"observations/camera_frame_{cam}"][:]
                if (
                    rgb_ds.shape != (num_steps + 1, 480, 640, 3)
                    or rgb_ds.dtype != np.uint8
                    or frame_ids.shape != (num_steps + 1,)
                    or not np.all(np.diff(frame_ids) == 1)
                    or any(rgb_ds[t].std() <= 5.0 for t in (0, num_steps // 2, num_steps))
                ):
                    raise ValueError(f"{path}: invalid, dropped, or blank '{cam}' RGB frames")

            resolved = path.resolve()
            source_str = (
                str(resolved.relative_to(PROJECT_ROOT))
                if resolved.is_relative_to(PROJECT_ROOT)
                else str(resolved)
            )
            splits[split].append(
                {
                    "case": path.stem,
                    "source": source_str,
                    "initial_condition_id": group_id,
                    "instruction": instruction,
                    "frames": num_steps,
                    "sha256": sha256_file(path),
                    "initial_state_sha256": snapshot_hash,
                }
            )

    if not all(splits.values()) or shared_contract is None:
        raise ValueError("LeRobot export requires non-empty 'train' and 'validation' splits.")
    return splits, shared_contract


def write_lerobot_split(
    destination: Path,
    split_name: str,
    episode_rows: list[dict[str, Any]],
    contract: dict[str, Any],
    repo_prefix: str = "local/ur_vla",
) -> None:
    """Encode one split into LeRobot v3 format and read back to verify numerical/video fidelity.

    Args:
        destination: Target split directory (e.g., ``lerobot/train``).
        split_name: ``"train"`` or ``"validation"``.
        episode_rows: Verified episode provenance records from :func:`audit_native_hdf5_episodes`.
        contract: Verified joint/camera data contract dictionary.
        repo_prefix: Local LeRobot repository ID prefix. Defaults to ``"local/ur_vla"``.
    """
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    repo_id = f"{repo_prefix}_{split_name}"
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (7,),
            "names": contract["state_names"],
        },
        "action": {
            "dtype": "float32",
            "shape": (7,),
            "names": contract["action_names"],
        },
        **{
            f"observation.images.{cam}": {
                "dtype": "video",
                "shape": (480, 640, 3),
                "names": ["height", "width", "channels"],
            }
            for cam in CAMERAS
        },
    }

    dataset = LeRobotDataset.create(
        repo_id,
        root=destination,
        fps=10,
        features=features,
        robot_type="ur5e_robotiq_2f85",
        image_writer_threads=4,
        encoder_threads=2,
        video_backend="torchcodec",
        rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=18, g=2, preset="fast"),
    )

    try:
        for row in episode_rows:
            src_file = (
                PROJECT_ROOT / row["source"]
                if not Path(row["source"]).is_absolute()
                else Path(row["source"])
            )
            with h5py.File(src_file, "r") as h5:
                for t in range(row["frames"]):
                    frame = {
                        "observation.state": h5["observations/robot_state"][t].astype("float32"),
                        "action": h5["actions"][t].astype("float32"),
                        "task": row["instruction"],
                    }
                    for cam in CAMERAS:
                        frame[f"observation.images.{cam}"] = h5[f"observations/rgb_{cam}"][t]
                    dataset.add_frame(frame)
                dataset.save_episode(parallel_encoding=False)
    finally:
        dataset.finalize()

    # --- Read-back audit: verify exact actions/states and H.264 decode error < 5/255 ---
    reader = LeRobotDataset(repo_id, root=destination, video_backend="torchcodec")
    expected_frames = sum(r["frames"] for r in episode_rows)
    if reader.num_episodes != len(episode_rows) or len(reader) != expected_frames:
        raise ValueError("Converted LeRobot episode or frame count does not match native HDF5s.")

    global_offset = 0
    max_rgb_mae = 0.0
    for row in episode_rows:
        n_frames = row["frames"]
        table_slice = reader.hf_dataset[global_offset : global_offset + n_frames]
        src_file = (
            PROJECT_ROOT / row["source"]
            if not Path(row["source"]).is_absolute()
            else Path(row["source"])
        )
        with h5py.File(src_file, "r") as h5:
            np.testing.assert_array_equal(table_slice["action"], h5["actions"][:].astype("float32"))
            np.testing.assert_array_equal(
                table_slice["observation.state"],
                h5["observations/robot_state"][:n_frames].astype("float32"),
            )
            np.testing.assert_allclose(
                table_slice["timestamp"], np.arange(n_frames) / 10.0, atol=5e-6
            )
            for sample_t in sorted({0, n_frames // 2, n_frames - 1}):
                decoded = reader[global_offset + sample_t]
                if decoded["task"] != row["instruction"]:
                    raise ValueError("Task instruction string mutated during LeRobot encoding.")
                for cam in CAMERAS:
                    rgb_uint8 = decoded[f"observation.images.{cam}"].permute(1, 2, 0).numpy() * 255.0
                    mae = float(np.abs(rgb_uint8 - h5[f"observations/rgb_{cam}"][sample_t]).mean())
                    max_rgb_mae = max(max_rgb_mae, mae)
                    if mae >= 5.0:
                        raise ValueError(f"Excessive H.264 decode MAE on '{cam}': {mae:.3f}")
        global_offset += n_frames

    write_json_atomic(
        destination / "provenance.json",
        {
            "split": split_name,
            "fps": 10,
            "episodes": episode_rows,
            "contract": contract,
            "max_sampled_rgb_mae_255": max_rgb_mae,
            "lerobot_commit": LEROBOT_COMMIT,
        },
    )


def convert_hdf5_directory_to_lerobot(
    raw_dir: Path,
    output_dir: Path | None = None,
    *,
    audit_only: bool = False,
) -> dict[str, int]:
    """Audit all ``*.hdf5`` episodes in ``raw_dir`` and optionally export ``train`` & ``validation`` splits.

    Args:
        raw_dir: Directory containing completed native ``.hdf5`` recordings.
        output_dir: Destination directory for ``train/`` and ``validation/`` LeRobot datasets
            (required unless ``audit_only=True``; must not already exist).
        audit_only: When ``True``, runs :func:`audit_native_hdf5_episodes` without writing output.

    Returns:
        Episode count summary ``{"train": N_train, "validation": N_val}``.
    """
    hdf5_paths = sorted(raw_dir.glob("*.hdf5"))
    if not hdf5_paths or any(p.name.endswith(".inprogress.hdf5") for p in hdf5_paths):
        raise ValueError(f"Expected completed '*.hdf5' episodes in {raw_dir}")
    if not audit_only and (output_dir is None or output_dir.exists()):
        raise ValueError("Provide a non-existent --output directory for LeRobot conversion.")

    splits, contract = audit_native_hdf5_episodes(hdf5_paths)
    counts = {split: len(rows) for split, rows in splits.items()}
    print("Validated native HDF5 episodes:", counts, flush=True)

    if not audit_only and output_dir is not None:
        verify_source_revision("lerobot", LEROBOT_COMMIT)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".convert-", dir=output_dir.parent) as stage_root:
            staged_out = Path(stage_root) / "dataset"
            staged_out.mkdir()
            for split_name, rows in splits.items():
                write_lerobot_split(staged_out / split_name, split_name, rows, contract)
            staged_out.rename(output_dir)

    return counts
