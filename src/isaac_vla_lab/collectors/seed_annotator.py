"""Seed dataset annotator for Isaac Lab Mimic and SkillGen data generation.

Pipeline Flow:
    [Verified Scripted HDF5 Demos (--sources)]
        ├── Verify SHA-256 digests, success flags & 10 Hz control timesteps
        ├── Derive live USD -> cuRobo JointFKModel to validate TCP forward kinematics
        ├── Extract object-centric trajectories & subtask start/termination signals via BaseTask
        ├── Write official Isaac Lab HDF5DatasetFileHandler seed file (without duplicating RGBs)
        └── Cross-check parsed subtask intervals via official DataGenInfoPool (Mimic & SkillGen)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from typing import Any

import h5py
import torch
from isaaclab.app import launch_simulation
from isaaclab.utils import instantiate
from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler

from ..planning.curobo_planner import JointFKModel
from ..planning.urdf_builder import derive_curobo_robot_from_usd
from ..tasks.color_tray_sorting.mimic_adapter import build_mimic_subtask_spec
from ..tasks.registry import get_task
from ..utils.io import CUROBO_COMMIT, read_json, sha256_file, verify_source_revision, write_json_atomic
from ..utils.runtime import configure_omniverse_runtime


def _extract_gripper_slice(actions: torch.Tensor) -> dict[str, torch.Tensor]:
    """Offline gripper slicer passed to ``DataGenInfoPool`` during seed boundary verification."""
    return {"gripper": actions[..., -1:]}


def verify_seed_pool_boundaries(
    collector_cfg: dict[str, Any],
    seed_hdf5_path: Path,
    expected_num_episodes: int,
) -> dict[str, Any]:
    """Load ``seed_hdf5_path`` into official ``DataGenInfoPool`` for both Mimic and SkillGen.

    Asserts that Isaac Lab's internal boundary parser recovers the exact half-open subtask
    frame ranges recorded during seed annotation.

    Args:
        collector_cfg: Mimic/SkillGen collector configuration dictionary.
        seed_hdf5_path: Path to the newly written seed ``.hdf5`` file.
        expected_num_episodes: Number of source episodes annotated into the seed file.

    Returns:
        Dictionary summarizing verified episode counts and parsed ranges for ``mimic`` and ``skillgen``.
    """
    from isaaclab_mimic.datagen.datagen_info_pool import DataGenInfoPool

    reader = HDF5DatasetFileHandler()
    reader.open(str(seed_hdf5_path))
    try:
        if reader.get_format_version() != 1 or reader.get_num_episodes() != expected_num_episodes:
            raise ValueError("Seed dataset format version or episode count mismatch.")
        for ep_name in reader.get_episode_names():
            ep = reader.load_episode(ep_name, "cpu")
            if not ep.success or not torch.isfinite(ep.data["actions"]).all():
                raise ValueError(f"Invalid or non-finite seed episode '{ep_name}'.")

        pool_summary: dict[str, Any] = {}
        eef_name = collector_cfg["eef_name"]
        stub_env = SimpleNamespace(actions_to_gripper_actions=_extract_gripper_slice)

        for mode in ("mimic", "skillgen"):
            spec = build_mimic_subtask_spec(collector_cfg, use_skillgen=(mode == "skillgen"))
            pool = DataGenInfoPool(stub_env, spec, "cpu")
            pool.load_from_dataset_file(str(seed_hdf5_path))

            with h5py.File(seed_hdf5_path, "r") as seed_file:
                for idx, bounds in enumerate(pool.subtask_boundaries[eef_name]):
                    prov = json.loads(seed_file[f"data/demo_{idx}"].attrs["provenance"])
                    if [list(b) for b in bounds] != prov[f"{mode}_ranges"]:
                        raise ValueError(
                            f"Official DataGenInfoPool ({mode}) parsed {bounds} != {prov[f'{mode}_ranges']}"
                        )
            pool_summary[mode] = {
                "episodes": pool.num_datagen_infos,
                "ranges": pool.subtask_boundaries[eef_name],
            }
        return pool_summary
    finally:
        reader.close()


def annotate_seed_dataset(args: Any) -> dict[str, Any]:
    """Annotate one or more scripted HDF5 episodes into a verified Mimic/SkillGen seed file.

    Args:
        args: Parsed CLI ``argparse.Namespace`` containing ``output`` (destination seed HDF5),
            ``sources`` (list of scripted HDF5 paths), ``config`` (collector JSON config),
            ``device``, and optional ``report``.

    Returns:
        Annotation and verification report dictionary.
    """
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing seed dataset: {args.output}")
    if not args.sources:
        raise ValueError("Provide at least one successful scripted HDF5 file via --sources.")

    collector_cfg = read_json(args.config)
    with h5py.File(args.sources[0], "r") as first_file:
        first_settings = json.loads(first_file.attrs["task_settings"])
        first_instruction = str(first_file.attrs["language"])

    task = get_task(first_settings)
    collector_cfg["control_dt_s"] = first_settings["control_dt_s"]

    source_records: list[dict[str, Any]] = []
    for src_path in args.sources:
        resolved = src_path.resolve()
        with h5py.File(resolved, "r") as src_file:
            parsed = task.parse_instruction(str(src_file.attrs["language"]))
            case_key = "-".join(parsed.values())
        source_records.append(
            {"case": case_key, "path": str(resolved), "sha256": sha256_file(resolved)}
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    run_parent = args.report.parent if args.report else args.output.parent
    run_parent.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {"operation": "annotate_seeds", "passed": False}

    with tempfile.TemporaryDirectory(prefix="runtime-seeds-", dir=run_parent) as tmp_dir:
        runtime_dir = Path(tmp_dir)
        configure_omniverse_runtime(runtime_dir)
        env_cfg = task.make_env_cfg(args.device, runtime_dir, first_settings)

        with launch_simulation(env_cfg, args):
            env = None
            try:
                env = instantiate(env_cfg)
                task.configure_episode(env, first_settings, first_instruction, "front")
                report["curobo_commit"] = verify_source_revision("curobo", CUROBO_COMMIT)

                _, curobo_robot_cfg = derive_curobo_robot_from_usd(env, runtime_dir, report)
                fk_model = JointFKModel(curobo_robot_cfg)

                with tempfile.TemporaryDirectory(
                    prefix=".seed-build-", dir=args.output.parent
                ) as stage_dir:
                    staged_seed = Path(stage_dir) / "seeds.hdf5"
                    handler = HDF5DatasetFileHandler()
                    handler.create(str(staged_seed), collector_cfg["env_name"])
                    summaries: list[dict[str, Any]] = []

                    try:
                        for src_info in source_records:
                            src_path = Path(src_info["path"])
                            if sha256_file(src_path) != src_info["sha256"]:
                                raise ValueError(f"Source file changed during annotation: {src_path}")
                            with h5py.File(src_path, "r") as src_h5:
                                ep_payload, prov_meta = task.build_seed_episode_payload(
                                    src_h5, fk_model, collector_cfg
                                )
                            ep = EpisodeData()
                            ep.data = ep_payload
                            ep.success = True
                            ep.seed = prov_meta["layout"]["seed"]
                            handler.write_episode(ep)
                            summaries.append(
                                {
                                    "case": src_info["case"],
                                    "source": src_info["path"],
                                    "source_sha256": src_info["sha256"],
                                    **prov_meta,
                                }
                            )
                    finally:
                        handler.close()

                    with h5py.File(staged_seed, "r+") as out_h5:
                        out_h5.attrs["seed_schema_version"] = 1
                        out_h5.attrs["policy_inputs"] = (
                            "RGB from verified source, robot_state, language; datagen_info excluded"
                        )
                        out_h5.attrs["mimic_config"] = json.dumps(collector_cfg)
                        for idx, summary in enumerate(summaries):
                            out_h5[f"data/demo_{idx}"].attrs["provenance"] = json.dumps(summary)

                    pool_check = verify_seed_pool_boundaries(
                        collector_cfg, staged_seed, len(source_records)
                    )
                    os.link(staged_seed, args.output)

                report.update(
                    passed=True,
                    seed_dataset=str(args.output),
                    seed_sha256=sha256_file(args.output),
                    seeds=summaries,
                    reader=pool_check,
                )
            except Exception as exc:
                report.update(passed=False, error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                try:
                    if env is not None:
                        env.close()
                finally:
                    if args.report:
                        write_json_atomic(args.report, report)
                    print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
                    shutil.rmtree(runtime_dir, ignore_errors=True)

    return report
