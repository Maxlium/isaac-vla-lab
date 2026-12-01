"""Task-dispatched initial-layout manifest generation and split case expansion.

Module Flow:
    [Task Config JSON (configs/tasks/red_right.json or sorting_6tasks.json)]
        + [Scene Config JSON (configs/env/color_tray_sorting.json)]
            │
            ▼
    generate_manifest_file()  -> get_task(scene_cfg).build_manifest(...) -> layouts.json
            │
            ▼
    expand_manifest_cases()   -> Expand (group x instruction) for train/val or frozen test
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
from typing import Any

from ..tasks.registry import get_task
from ..utils.io import PROJECT_ROOT, read_json, sha256_file, write_json_atomic

VALID_SPLITS: tuple[str, str, str] = ("test", "validation", "train")

# Built-in task preset aliases mapped to configs/tasks/<preset>.json
TASK_PRESETS: dict[str, Path] = {
    "red_right": PROJECT_ROOT / "configs" / "tasks" / "red_right.json",
    "sorting_6tasks": PROJECT_ROOT / "configs" / "tasks" / "sorting_6tasks.json",
}


def resolve_task_config(task_arg: str | Path) -> tuple[Path, dict[str, Any]]:
    """Resolve either a preset name (``"red_right"``, ``"sorting_6tasks"``) or JSON path.

    Args:
        task_arg: Preset identifier string or path to a task JSON file under ``configs/tasks/``.

    Returns:
        Tuple ``(resolved_path, parsed_dict)``.
    """
    key = str(task_arg)
    if key in TASK_PRESETS:
        cfg_path = TASK_PRESETS[key]
    else:
        cfg_path = Path(task_arg).resolve()
    if not cfg_path.is_file():
        presets = ", ".join(sorted(TASK_PRESETS))
        raise FileNotFoundError(
            f"Task config '{task_arg}' not found. Pass a valid JSON path or preset ({presets})."
        )
    return cfg_path, read_json(cfg_path)


def generate_manifest_file(
    output_path: Path,
    scene_path: Path,
    task_cfg: dict[str, Any],
    split_counts: dict[str, int] | None = None,
    seed: int | None = None,
    avoid_manifests: list[Path] | None = None,
) -> dict[str, Any]:
    """Build and atomically save a disjoint ``train`` / ``validation`` / ``test`` manifest JSON.

    Args:
        output_path: Destination ``layouts.json`` path (must not already exist).
        scene_path: Scene configuration JSON path (e.g., ``configs/env/color_tray_sorting.json``).
        task_cfg: Parsed task configuration dictionary specifying ``layout_strategy``,
            ``instructions``, ``default_splits``, and ``default_seed``.
        split_counts: Optional override ``{"train": int, "validation": int, "test": int}``.
        seed: Optional RNG seed override; defaults to ``task_cfg["default_seed"]``.
        avoid_manifests: Optional list of existing manifest JSON paths whose layouts must be excluded.

    Returns:
        Written manifest dictionary.
    """
    if output_path.exists():
        raise FileExistsError(f"Manifest output already exists: {output_path}")

    defaults = task_cfg.get("default_splits", {"train": 36, "validation": 6, "test": 12})
    counts = {
        split: int((split_counts or {}).get(split, defaults[split])) for split in VALID_SPLITS
    }
    if min(counts.values()) < 0 or counts["train"] < 1 or counts["validation"] < 1:
        raise ValueError(
            "Manifest requires >= 1 train layout, >= 1 validation layout, and >= 0 test layouts."
        )

    active_seed = int(task_cfg.get("default_seed", 42) if seed is None else seed)
    avoid_paths = list(avoid_manifests or [])
    excluded_groups = [
        grp for m_path in avoid_paths for grp in read_json(m_path)["groups"].values()
    ]

    scene_cfg = read_json(scene_path)
    task = get_task(scene_cfg)

    manifest = task.build_manifest(
        scene_cfg=scene_cfg,
        task_cfg=task_cfg,
        split_counts=counts,
        seed=active_seed,
        excluded_groups=excluded_groups,
    )
    manifest["scene_sha256"] = sha256_file(scene_path)
    manifest["excluded_manifest_sha256"] = [sha256_file(p) for p in avoid_paths]

    write_json_atomic(output_path, manifest)
    split_summary = dict(Counter(g["split"] for g in manifest["groups"].values()))
    print(f"Saved manifest to {output_path} | Independent layouts: {split_summary}", flush=True)
    return manifest


def expand_manifest_cases(
    manifest: dict[str, Any],
    splits: tuple[str, ...] = ("train", "validation"),
) -> dict[str, dict[str, Any]]:
    """Expand each layout group in ``splits`` across ``manifest["instructions"]``.

    Every instruction expanded from a physical layout group inherits that group's ``split``
    so an initial physical state can never leak across ``train``, ``validation``, and ``test``.

    Args:
        manifest: Parsed ``layouts.json`` dictionary containing ``instructions`` and ``groups``.
        splits: Tuple of splits to expand. Batch collection uses ``("train", "validation")``;
            frozen policy evaluation passes ``("test",)``.

    Returns:
        Ordered mapping ``{f"{group_id}-{instruction_key}": case_spec_dict}``.
    """
    instructions = manifest.get("instructions", [])
    if not instructions or len(set(instructions)) != len(instructions):
        raise ValueError("Manifest must define a non-empty list of unique instruction keys.")

    for group_id, spec in manifest["groups"].items():
        if not re.fullmatch(r"[a-z0-9-]+", group_id) or spec.get("split") not in VALID_SPLITS:
            raise ValueError(f"Invalid manifest group ID or split assignment: {group_id!r}")

    return {
        f"{group_id}-{inst_key}": spec | {"group": group_id, "case": inst_key}
        for group_id, spec in manifest["groups"].items()
        if spec["split"] in splits
        for inst_key in instructions
    }
