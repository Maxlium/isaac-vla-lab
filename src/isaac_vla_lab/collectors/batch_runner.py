"""Multi-GPU batch demonstration scheduler shared by Scripted, Mimic, and SkillGen scripts.

Batch Execution Architecture:
    [Parent Orchestrator (.venv Python)]
        ├── Acquire exclusive POSIX flock on <output>/collection.lock
        ├── Verify scene_sha256 & collection.json provenance identity
        ├── Expand train + validation cases from manifest (keeping test layouts frozen)
        ├── Skip already-verified HDF5 episodes whose SHA-256 matches reports/<case_id>.json
        └── Dispatch remaining cases across --gpus queues -> spawn isolated ISAAC_PYTHON workers
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from ..datasets.manifest import expand_manifest_cases
from ..utils.io import PROJECT_ROOT, read_json, sha256_file, write_json_atomic
from ..utils.runtime import build_simulation_env, get_isaac_python


def _collect_single_case_worker(
    collector_script: Path,
    collector_method: str,
    args: Any,
    case_id: str,
    case_spec: dict[str, Any],
    gpu_id: str,
    manifest_sha256: str,
) -> None:
    """Spawn one isolated ``ISAAC_PYTHON`` subprocess to collect and verify ``case_id``."""
    hdf5_path = args.output / "raw" / f"{case_id}.hdf5"
    report_path = args.records / "reports" / f"{case_id}.json"

    # Resume check: skip episodes that already have a verified report and matching file hash.
    if hdf5_path.exists():
        saved = read_json(report_path)
        if saved.get("passed") and saved.get("recording", {}).get("dataset_sha256") == sha256_file(
            hdf5_path
        ):
            return
        raise RuntimeError(f"Existing HDF5 lacks a matching verified report: {hdf5_path}")

    env = build_simulation_env(gpu_id, headless=True)
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    # Serialize the manifest group's layout fields cleanly so any task's layout schema passes through.
    layout_payload = {
        k: v
        for k, v in case_spec.items()
        if k not in ("group", "case", "split")
    }

    command = [
        str(get_isaac_python()),
        "-B",
        str(collector_script),
        "single",
        str(hdf5_path),
        "--scene",
        str(args.scene),
        "--config",
        str(args.config),
        "--case",
        case_spec["case"],
        "--layout",
        str(case_spec.get("layout", "default")),
        "--seed",
        str(case_spec.get("seed", 42)),
        "--layout-json",
        json.dumps(layout_payload, separators=(",", ":")),
        "--split",
        case_spec["split"],
        "--group",
        case_spec["group"],
        "--manifest-sha256",
        manifest_sha256,
        "--report",
        str(report_path),
        "--device",
        "cpu",
        "--viz",
        "none",
        "--kit_args",
        "--/renderer/multiGpu/activeCudaGpus=0, --/renderer/multiGpu/enabled=false",
    ]
    if collector_method in ("mimic", "skillgen"):
        command.extend(["--seed-dataset", str(args.seed_dataset.resolve())])

    args.records.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(mode="w+b", dir=args.records) as worker_log:
        try:
            proc = subprocess.run(
                command,
                env=env,
                stdout=worker_log,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
            )
            if (
                proc.returncode != 0
                or not report_path.exists()
                or not read_json(report_path).get("passed")
                or not hdf5_path.is_file()
            ):
                raise RuntimeError(
                    f"Worker exited without publishing a verified episode (exit={proc.returncode})."
                )
        except (subprocess.TimeoutExpired, RuntimeError) as err:
            worker_log.seek(0, 2)
            worker_log.seek(max(0, worker_log.tell() - 6000))
            write_json_atomic(
                args.records / "failures" / f"{case_id}.json",
                {
                    "error": str(err),
                    "gpu": gpu_id,
                    "command": command,
                    "log_tail": worker_log.read().decode(errors="replace"),
                },
            )
            raise RuntimeError(
                f"Case '{case_id}' failed on GPU {gpu_id}; see {args.records / 'failures'}"
            ) from err

    print(f"[{collector_method}] Collected {case_id} on GPU {gpu_id}", flush=True)


def run_batch_collection(
    collector_method: str,
    collector_script: Path,
    args: Any,
) -> None:
    """Schedule bounded parallel ``ISAAC_PYTHON`` workers across GPUs for a frozen manifest.

    Args:
        collector_method: One of ``"script"``, ``"mimic"``, or ``"skillgen"``.
        collector_script: Path to the top-level collector entrypoint script (invoked in ``single`` mode).
        args: Parsed batch CLI ``argparse.Namespace`` containing ``manifest``, ``output``,
            ``records``, ``scene``, ``config``, optional ``seed_dataset``, ``gpus``,
            ``timeout``, ``limit``, and ``keep_going``.
    """
    if collector_method in ("mimic", "skillgen") and not getattr(args, "seed_dataset", None):
        raise ValueError(f"{collector_method} batch collection requires --seed-dataset.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be a positive integer.")
    if args.timeout <= 0:
        raise ValueError("--timeout must be positive.")

    gpus = [g.strip() for g in str(args.gpus).split(",") if g.strip()]
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("--gpus must list distinct, non-empty GPU selectors (e.g., '0' or '0,1').")

    output_dir = args.output.resolve()
    records_dir = args.records.resolve() if args.records else output_dir
    args.output = output_dir
    args.records = records_dir

    manifest = read_json(args.manifest)
    if manifest["scene_sha256"] != sha256_file(args.scene):
        raise ValueError("Scene JSON SHA-256 differs from the manifest's recorded scene_sha256.")

    manifest_hash = sha256_file(args.manifest)
    seed_hash = (
        sha256_file(args.seed_dataset)
        if getattr(args, "seed_dataset", None)
        else None
    )
    identity: dict[str, Any] = {
        "manifest_sha256": manifest_hash,
        "config_sha256": sha256_file(args.config),
        "method": collector_method,
        "seed_sha256": seed_hash,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    if records_dir != output_dir:
        identity["dataset_root"] = str(output_dir)
        records_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "collection.lock").open("a") as lock_handle:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

        state_file = records_dir / "collection.json"
        if state_file.exists() and read_json(state_file) != identity:
            raise ValueError(
                f"Output directory {output_dir} already belongs to a different collection config."
            )
        write_json_atomic(state_file, identity)

        pending_cases: list[tuple[str, dict[str, Any]]] = []
        for case_id, spec in expand_manifest_cases(manifest, splits=("train", "validation")).items():
            if (output_dir / "raw" / f"{case_id}.hdf5").exists():
                _collect_single_case_worker(
                    collector_script, collector_method, args, case_id, spec, gpus[0], manifest_hash
                )
            else:
                pending_cases.append((case_id, spec))

        if args.limit is not None:
            pending_cases = pending_cases[: args.limit]

        def _gpu_worker_loop(gpu_id: str, queue_slice: list[tuple[str, dict[str, Any]]]) -> list[str]:
            failures: list[str] = []
            for cid, cspec in queue_slice:
                try:
                    _collect_single_case_worker(
                        collector_script, collector_method, args, cid, cspec, gpu_id, manifest_hash
                    )
                except RuntimeError as err:
                    if not args.keep_going:
                        raise
                    failures.append(cid)
                    print(err, flush=True)
            return failures

        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futures = [
                pool.submit(_gpu_worker_loop, gpu_id, pending_cases[idx :: len(gpus)])
                for idx, gpu_id in enumerate(gpus)
            ]
            failed_ids = [cid for fut in as_completed(futures) for cid in fut.result()]

        if failed_ids:
            raise RuntimeError(
                f"{len(failed_ids)} batch cases failed: {', '.join(sorted(failed_ids))}"
            )
