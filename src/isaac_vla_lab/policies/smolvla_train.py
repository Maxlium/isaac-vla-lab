"""Leak-free SmolVLA training workspace preparation and Accelerate trainer orchestration.

Training Architecture:
    1. prepare_training_workspace()
        ├── Verify zero overlap in initial_condition_id / initial_state_sha256 / sha256
        ├── Merge train + validation metadata views without re-encoding H.264 video shards
        ├── Compute normalization stats strictly from selected training episodes (no val leakage)
        ├── Solve task-wise holdout fraction so LeRobot's internal splitter recovers exact val IDs
        └── Save SmolVLAConfig + pre/post processors + symlink pinned base model.safetensors
    2. build_accelerate_train_command() / run_smolvla_training()
        ├── Launch multi-GPU BF16 Accelerate -> lerobot.scripts.lerobot_train
        │   (vision encoder frozen; action expert + state projection trained)
        └── Parse validation eval_loss curve and symlink checkpoints/best -> lowest-loss step
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from datetime import datetime
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from ..utils.io import LEROBOT_COMMIT, read_json, sha256_file, write_json_atomic

TRAINING_REPO_ID: str = "local/ur_vla_training"


def compute_holdout_fraction(
    train_instructions: Iterable[str],
    validation_instructions: Iterable[str],
) -> float:
    """Solve for ``eval_split`` so LeRobot's ``ceil(total * fraction)`` rule recovers validation counts.

    Args:
        train_instructions: Sequence of language instruction strings across selected train episodes.
        validation_instructions: Sequence of language instruction strings across validation episodes.

    Returns:
        Midpoint float fraction ``f`` satisfying ``ceil((N_tr + N_val) * f) == N_val`` for every task.
    """
    tr_counts = Counter(train_instructions)
    val_counts = Counter(validation_instructions)
    if not tr_counts or tr_counts.keys() != val_counts.keys():
        raise ValueError("Every task instruction must appear in both train and validation splits.")

    totals = {task: tr_counts[task] + val_counts[task] for task in tr_counts}
    lower = max((val_counts[t] - 1) / totals[t] for t in totals)
    upper = min(val_counts[t] / totals[t] for t in totals)
    if lower >= upper:
        raise ValueError("Cannot represent task-wise validation counts with a single holdout fraction.")
    return (lower + upper) / 2.0


def _read_verified_split_provenance(
    split_dir: Path,
    lerobot_ds: Any,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Verify that ``provenance.json`` matches ``lerobot_ds.meta.episodes`` ordering."""
    prov_rows = read_json(split_dir / "provenance.json")["episodes"]
    ds_tasks = [entry[0] for entry in lerobot_ds.meta.episodes["tasks"]]
    if [row["instruction"] for row in prov_rows] != ds_tasks:
        raise ValueError(f"Provenance episode order differs from LeRobot metadata in {split_dir}")
    return prov_rows, ds_tasks


def _aggregate_subset_stats(train_dir: Path, episode_indices: list[int]) -> dict[str, Any]:
    """Aggregate LeRobot per-episode statistics strictly over ``episode_indices``."""
    from lerobot.datasets.compute_stats import aggregate_stats
    from lerobot.datasets.io_utils import cast_stats_to_numpy
    from lerobot.utils.utils import unflatten_dict
    from pyarrow import dataset as arrow_ds

    meta_table = arrow_ds.dataset(train_dir / "meta" / "episodes", format="parquet")
    stat_cols = [col for col in meta_table.schema.names if col.startswith("stats/")]
    rows = meta_table.to_table(
        columns=["episode_index", *stat_cols],
        filter=arrow_ds.field("episode_index").isin(episode_indices),
    ).to_pylist()
    if sorted(r["episode_index"] for r in rows) != episode_indices:
        raise ValueError("Requested training subset episode indices missing from Parquet stats.")
    return aggregate_stats(
        [cast_stats_to_numpy(unflatten_dict({k[6:]: r[k] for k in stat_cols})) for r in rows]
    )


def prepare_training_workspace(
    dataset_root: Path,
    workspace_dir: Path,
    train_cfg: dict[str, Any],
    *,
    allow_download: bool = False,
    train_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Create a leak-free SmolVLA training workspace combining ``train`` and ``validation`` splits.

    Args:
        dataset_root: Directory containing ``train/`` and ``validation/`` LeRobot datasets.
        workspace_dir: New directory to populate with ``dataset/``, ``initial_model/``,
            and ``preparation.json``.
        train_cfg: Parsed ``configs/train/smolvla.json`` dictionary.
        allow_download: ``True`` fetches pinned HuggingFace model/tokenizer files into ``.cache``;
            ``False`` enforces offline cache lookup.
        train_indices: Optional 0-based subset of training episode indices; ``None`` uses all.

    Returns:
        Written ``preparation.json`` metadata dictionary.
    """
    from huggingface_hub import snapshot_download
    from lerobot.configs import FeatureType
    from lerobot.datasets.dataset_tools import merge_datasets
    from lerobot.datasets.io_utils import write_stats
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.utils.feature_utils import dataset_to_policy_features

    if workspace_dir.exists():
        raise FileExistsError(f"Workspace already exists: {workspace_dir}")

    train_dir, val_dir = dataset_root / "train", dataset_root / "validation"
    train_ds = LeRobotDataset("local/train", root=train_dir, video_backend="torchcodec")
    val_ds = LeRobotDataset("local/validation", root=val_dir, video_backend="torchcodec")
    if train_ds.fps != 10 or val_ds.fps != 10:
        raise ValueError("VLA control contract requires 10 Hz LeRobot datasets.")

    train_rows, train_tasks = _read_verified_split_provenance(train_dir, train_ds)
    val_rows, val_tasks = _read_verified_split_provenance(val_dir, val_ds)
    for key in ("initial_condition_id", "initial_state_sha256", "sha256"):
        seen = {r[key] for r in train_rows if key in r}
        if seen & {r[key] for r in val_rows if key in r}:
            raise ValueError(f"Data leakage detected: train and validation overlap on '{key}'.")

    eval_indices = list(range(train_ds.num_episodes, train_ds.num_episodes + val_ds.num_episodes))
    if train_indices is None:
        active_train_ids = list(range(train_ds.num_episodes))
        stats = train_ds.meta.stats
        selected_subset = None
    else:
        if (
            not train_indices
            or any(type(i) is not int or not 0 <= i < train_ds.num_episodes for i in train_indices)
            or len(set(train_indices)) != len(train_indices)
        ):
            raise ValueError("train_indices must be unique integers within [0, num_train_episodes).")
        active_train_ids = sorted(train_indices)
        stats = _aggregate_subset_stats(train_dir, active_train_ids)
        selected_subset = active_train_ids + eval_indices

    fraction = compute_holdout_fraction([train_tasks[i] for i in active_train_ids], val_tasks)

    base_model_dir = Path(
        snapshot_download(
            train_cfg["base_model"],
            revision=train_cfg["base_revision"],
            allow_patterns=["config.json", "model.safetensors"],
            local_files_only=not allow_download,
        )
    )
    vlm_dir = snapshot_download(
        train_cfg["vlm_model"],
        revision=train_cfg["vlm_revision"],
        allow_patterns=["*.json", "*.txt"],
        ignore_patterns=["onnx/*"],
        local_files_only=not allow_download,
    )
    if sha256_file(base_model_dir / "model.safetensors") != train_cfg["base_sha256"]:
        raise ValueError("Pinned SmolVLA base model SHA-256 mismatch.")

    workspace_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=workspace_dir.parent) as stage_root:
        staged = Path(stage_root) / "prepared"
        staged.mkdir()
        merged_dir = staged / "dataset"

        merged_ds = merge_datasets(
            [train_ds, val_ds],
            output_repo_id=TRAINING_REPO_ID,
            output_dir=merged_dir,
            concatenate_videos=False,
            concatenate_data=False,
        )
        if selected_subset is None:
            shutil.copy2(train_dir / "meta" / "stats.json", merged_dir / "meta" / "stats.json")
        else:
            write_stats(stats, merged_dir)

        episodes_by_task: dict[str, list[int]] = {}
        all_tasks = merged_ds.meta.episodes["tasks"]
        for ep_idx in active_train_ids + eval_indices:
            episodes_by_task.setdefault(all_tasks[ep_idx][0], []).append(ep_idx)
        recovered_val = sorted(
            idx
            for ids in episodes_by_task.values()
            for idx in ids[-math.ceil(len(ids) * fraction) :]
        )
        if recovered_val != eval_indices:
            raise ValueError("LeRobot holdout indices would diverge from prepared validation set.")

        init_model_dir = staged / "initial_model"
        init_model_dir.mkdir()
        policy_cfg = SmolVLAConfig.from_pretrained(str(base_model_dir))
        features = dataset_to_policy_features(train_ds.features)
        policy_cfg.input_features = {k: v for k, v in features.items() if v.type != FeatureType.ACTION}
        policy_cfg.output_features = {k: v for k, v in features.items() if v.type == FeatureType.ACTION}

        expected_inputs = {
            "observation.state",
            "observation.images.front",
            "observation.images.wrist",
        }
        if set(policy_cfg.input_features) != expected_inputs:
            raise ValueError(f"Unexpected policy input features: {set(policy_cfg.input_features)}")
        if (
            policy_cfg.input_features["observation.state"].shape != (7,)
            or policy_cfg.action_feature.shape != (7,)
        ):
            raise ValueError("Expected 7D proprioceptive state and 7D action features.")

        policy_cfg.vlm_model_name = vlm_dir
        policy_cfg.load_vlm_weights = False
        policy_cfg.push_to_hub = False
        policy_cfg.chunk_size = train_cfg["chunk_size"]
        policy_cfg.n_action_steps = train_cfg["execute_chunk_steps"]

        policy_cfg.device = "cpu"
        pre_proc, post_proc = make_pre_post_processors(policy_cfg, dataset_stats=stats)
        pre_proc.save_pretrained(init_model_dir)
        post_proc.save_pretrained(init_model_dir)
        policy_cfg.device = "cuda"
        policy_cfg.save_pretrained(init_model_dir)
        (init_model_dir / "model.safetensors").symlink_to(base_model_dir / "model.safetensors")

        prep_record = {
            "lerobot_commit": LEROBOT_COMMIT,
            "base_revision": train_cfg["base_revision"],
            "base_sha256": train_cfg["base_sha256"],
            "vlm_revision": train_cfg["vlm_revision"],
            "dataset_root": str(dataset_root),
            "eval_split": fraction,
            "train_episodes": len(active_train_ids),
            "validation_episodes": val_ds.num_episodes,
            "dataset_episode_indices": selected_subset,
            "validation_indices": recovered_val,
            "training_statistics_sha256": sha256_file(merged_dir / "meta" / "stats.json"),
            "source_provenance_sha256": {
                s: sha256_file(dataset_root / s / "provenance.json")
                for s in ("train", "validation")
            },
            "policy_config_sha256": sha256_file(init_model_dir / "config.json"),
        }
        write_json_atomic(staged / "preparation.json", prep_record)
        staged.rename(workspace_dir)

    return prep_record


def build_accelerate_train_command(
    workspace_dir: Path,
    output_dir: Path,
    train_cfg: dict[str, Any],
    gpus: list[str],
    rendezvous_port: int = 29605,
) -> list[str]:
    """Verify workspace integrity and construct the Accelerate + ``lerobot_train`` CLI command.

    Args:
        workspace_dir: Prepared workspace directory containing ``preparation.json``.
        output_dir: Destination training run directory (e.g., ``outputs/run/training``).
        train_cfg: Parsed ``configs/train/smolvla.json`` dictionary.
        gpus: Distinct GPU device selector strings (e.g., ``["0", "1"]``).
        rendezvous_port: Local TCP port for multi-GPU Accelerate rendezvous.

    Returns:
        Full argument vector ready for ``subprocess.run`` or shell inspection.
    """
    prep = read_json(workspace_dir / "preparation.json")
    if prep["training_statistics_sha256"] != sha256_file(
        workspace_dir / "dataset" / "meta" / "stats.json"
    ):
        raise ValueError("Prepared training normalization statistics have been modified.")

    init_model = workspace_dir / "initial_model"
    if prep["policy_config_sha256"] != sha256_file(init_model / "config.json"):
        raise ValueError("Prepared initial_model/config.json has been modified.")
    if (
        prep["base_sha256"] != train_cfg["base_sha256"]
        or sha256_file(init_model / "model.safetensors") != train_cfg["base_sha256"]
    ):
        raise ValueError("Prepared base model checkpoint SHA-256 mismatch.")

    saved_model_cfg = read_json(init_model / "config.json")
    if (saved_model_cfg["chunk_size"], saved_model_cfg["n_action_steps"]) != (
        train_cfg["chunk_size"],
        train_cfg["execute_chunk_steps"],
    ):
        raise ValueError("Re-run 'prepare' when changing chunk_size or execute_chunk_steps.")

    repo_id = TRAINING_REPO_ID
    info_path = workspace_dir / "dataset" / "meta" / "info.json"
    if info_path.is_file():
        # Preserve compatibility with workspaces prepared under earlier repo_id labels.
        repo_id = read_json(info_path).get("repo_id", TRAINING_REPO_ID)

    cmd = [sys.executable, "-B", "-m", "accelerate.commands.launch"]
    if len(gpus) > 1:
        cmd.append("--multi_gpu")
    cmd += [
        "--num_processes",
        str(len(gpus)),
        "--num_machines",
        "1",
        "--mixed_precision",
        "bf16",
        "--num_cpu_threads_per_process",
        "4",
        "--main_process_port",
        str(rendezvous_port),
        "--dynamo_backend=no",
        "-m",
        "lerobot.scripts.lerobot_train",
    ]

    flags: dict[str, Any] = {
        "policy.path": init_model,
        "policy.device": "cuda",
        "policy.use_amp": "false",
        "policy.push_to_hub": "false",
        "policy.freeze_vision_encoder": "true",
        "policy.train_expert_only": "true",
        "policy.train_state_proj": "true",
        "policy.optimizer_lr": train_cfg["learning_rate"],
        "policy.scheduler_warmup_steps": train_cfg["warmup_steps"],
        "policy.scheduler_decay_steps": train_cfg["steps"],
        "dataset.repo_id": repo_id,
        "dataset.root": workspace_dir / "dataset",
        "dataset.video_backend": "torchcodec",
        "dataset.eval_split": prep["eval_split"],
        "dataset.use_imagenet_stats": "false",
        "dataset.image_transforms.enable": "false",
        "num_workers": train_cfg["workers_per_gpu"],
        "prefetch_factor": train_cfg.get("prefetch_factor", 2),
        "batch_size": train_cfg["batch_size_per_gpu"],
        "steps": train_cfg["steps"],
        "seed": train_cfg["seed"],
        "eval_steps": train_cfg["eval_interval"],
        "save_freq": train_cfg["eval_interval"],
        "log_freq": min(50, train_cfg["steps"]),
        "max_eval_samples": 0,
        "env_eval_freq": 0,
        "wandb.enable": "false",
        "output_dir": output_dir,
        "job_name": output_dir.name,
    }
    if prep.get("dataset_episode_indices") is not None:
        flags["dataset.episodes"] = json.dumps(
            prep["dataset_episode_indices"], separators=(",", ":")
        )

    return cmd + [f"--{k}={v}" for k, v in flags.items()]


def run_smolvla_training(
    workspace_dir: Path,
    output_dir: Path,
    train_cfg: dict[str, Any],
    gpus: list[str],
    rendezvous_port: int = 29605,
) -> dict[str, Any]:
    """Execute SmolVLA fine-tuning, consolidate logs/summary inside ``output_dir``, and symlink ``best``.

    Because official ``lerobot_train`` expects ``output_dir`` not to exist prior to launch,
    stdout/stderr streams to a temporary sibling file during training and is moved into
    ``<output_dir>/train.log`` alongside ``<output_dir>/train_summary.json`` upon completion.

    Args:
        workspace_dir: Prepared training workspace directory (e.g., ``training/prepared_workspace_120ep``).
        output_dir: Destination run directory (e.g., ``training/smolvla_120ep_20k_steps``; must not exist).
        train_cfg: Parsed ``configs/train/smolvla.json`` dictionary.
        gpus: GPU device selector strings.
        rendezvous_port: Local TCP port for Accelerate multi-GPU coordination.

    Returns:
        Training run summary dictionary written to ``<output_dir>/train_summary.json``.
    """
    if output_dir.exists():
        raise FileExistsError(f"Training output directory already exists: {output_dir}")

    command = build_accelerate_train_command(
        workspace_dir, output_dir, train_cfg, gpus, rendezvous_port
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_log = output_dir.parent / f".{output_dir.name}.running.log"
    final_log = output_dir / "train.log"
    summary_path = output_dir / "train_summary.json"

    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(gpus),
        NCCL_CUMEM_HOST_ENABLE="0",
        NCCL_P2P_DISABLE="1",
        NCCL_IB_DISABLE="1",
        OMP_NUM_THREADS="4",
    )

    record: dict[str, Any] = {
        "command": command,
        "started": datetime.now().astimezone().isoformat(),
        "settings": train_cfg,
        "gpus": gpus,
        "lerobot_commit": LEROBOT_COMMIT,
        "packages": {
            pkg: importlib.metadata.version(pkg) for pkg in ("torch", "accelerate", "lerobot")
        },
    }

    with staging_log.open("x", encoding="utf-8") as log_stream:
        try:
            proc = subprocess.run(
                command, stdout=log_stream, stderr=subprocess.STDOUT, env=env
            )
            record["returncode"] = proc.returncode
            if proc.returncode != 0:
                raise RuntimeError(
                    f"LeRobot trainer exited with code {proc.returncode}; inspect {final_log}"
                )

            eval_scores = [
                {"step": int(step), "loss": float(loss)}
                for step, loss in re.findall(
                    r"step (\d+): eval_loss=([^\s]+)", staging_log.read_text(errors="replace")
                )
            ]
            if eval_scores and all(math.isfinite(item["loss"]) for item in eval_scores):
                best_entry = min(eval_scores, key=lambda item: item["loss"])
                ckpt_root = output_dir / "checkpoints"
                best_dir = next(
                    p for p in ckpt_root.iterdir()
                    if p.name.isdigit() and int(p.name) == best_entry["step"]
                )
                (ckpt_root / "best").symlink_to(best_dir.name, target_is_directory=True)
                record.update(validation=eval_scores, best_checkpoint=str(best_dir))
        finally:
            output_dir.mkdir(parents=True, exist_ok=True)
            log_stream.flush()
            if staging_log.exists():
                staging_log.replace(final_log)
            record["completed"] = datetime.now().astimezone().isoformat()
            write_json_atomic(summary_path, record)

    return record
