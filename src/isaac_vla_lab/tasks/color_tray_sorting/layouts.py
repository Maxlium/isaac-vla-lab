"""Instruction grammar, initial cube layout resolution, and disjoint split manifest builders.

Supported Task Variants on the Color-Tray Sorting Scene:
    1. ``stratified_red_grid`` (configs/tasks/red_right.json):
        - Single instruction: ``"Put the red cube into the right tray."`` (``red-right``)
        - Green and blue cubes remain at fixed nominal positions; red cube is sampled on an
          N x N grid partitioned into 3 x 3 spatial regions interleaved across train/val/test.
    2. ``color_permutations`` (configs/tasks/sorting_6tasks.json):
        - All 6 instructions: ``{red, green, blue} x {left, right}``
        - Permutes the 3 cube colors across 3 tabletop slots + uniform XY jitter (<= 0.05 m)
          while enforcing a minimum 6D Euclidean separation across all splits.

Unified Layout Representation:
    Every generated manifest group stores ``cube_xy_m: {"red": [x, y], "green": [x, y], "blue": [x, y]}``
    (alongside ``positions_xy_m`` for backward compatibility with v1 manifests), so downstream
    collectors, replay, and evaluators resolve any layout through one uniform code path.
"""

from __future__ import annotations

from collections.abc import Iterable
import copy
from itertools import permutations
import re
from typing import Any

import numpy as np

# Canonical mapping from semantic color names to Isaac Lab scene rigid-object keys
CUBE_NAMES: dict[str, str] = {"red": "cube", "green": "cube_green", "blue": "cube_blue"}
COLORS: tuple[str, str, str] = ("red", "green", "blue")
SPLITS: tuple[str, str, str] = ("test", "validation", "train")


def parse_sorting_instruction(instruction: str) -> dict[str, str]:
    """Validate and parse a language sorting command into target ``color`` and ``tray`` side.

    Args:
        instruction: Exact English sentence matching
            ``"Put the {red|green|blue} cube into the {left|right} tray."`` (including period).

    Returns:
        Dictionary ``{"color": "<red|green|blue>", "tray": "<left|right>"}``.

    Raises:
        ValueError: If ``instruction`` deviates from the canonical template.
    """
    match = re.fullmatch(r"Put the (red|green|blue) cube into the (left|right) tray\.", instruction)
    if match is None:
        raise ValueError(
            f"Unsupported sorting instruction: {instruction!r}. "
            "Expected: 'Put the {red|green|blue} cube into the {left|right} tray.'"
        )
    return {"color": match[1], "tray": match[2]}


def validate_cube_footprints(resolved_scene: dict[str, Any], positions_xy_m: np.ndarray) -> None:
    """Verify that all initial cube footprints stay inside the table and clear of trays/neighbors.

    Enforces a minimum ``1 cm`` margin from table edges, ``1 cm`` gap between cube footprints,
    and ``1 cm`` clearance outside tray walls before physics simulation starts.

    Args:
        resolved_scene: Scene settings dictionary containing ``cube_size_m``, ``tray``, and ``trays``.
        positions_xy_m: Float array of shape ``(3, 2)`` giving world ``(x, y)`` cube centers in meters.

    Raises:
        ValueError: If any geometric placement constraint is violated.
    """
    half_cube = float(resolved_scene["cube_size_m"]) / 2.0
    table_half_xy = np.array([0.8, 0.6], dtype=float)

    for idx, center_xy in enumerate(positions_xy_m):
        if np.any(np.abs(center_xy) + half_cube > table_half_xy - 0.01):
            raise ValueError(f"Initial cube footprint leaves tabletop bounds: {center_xy.tolist()}")

        for neighbor_xy in positions_xy_m[idx + 1 :]:
            if np.all(np.abs(center_xy - neighbor_xy) < resolved_scene["cube_size_m"] + 0.01):
                raise ValueError("Initial cube footprints overlap or have < 1 cm separation.")

        for tray_spec in resolved_scene["trays"].values():
            tray_half = (
                np.asarray(resolved_scene["tray"]["inner_size_m"], dtype=float) / 2.0
                + float(resolved_scene["tray"]["wall_thickness_m"])
                + half_cube
                + 0.01
            )
            if np.all(np.abs(center_xy - np.asarray(tray_spec["center_xy_m"])) < tray_half):
                raise ValueError("Initial cube footprint overlaps a destination tray.")


def resolve_sorting_layout(
    scene_cfg: dict[str, Any],
    layout_spec: dict[str, Any],
) -> dict[str, Any]:
    """Resolve a layout specification into concrete world ``(x, y)`` coordinates for all 3 cubes.

    Supports both unified ``cube_xy_m`` entries and legacy v1 specifications (``red_xy_m`` or
    ``layout``/``slot_colors`` + ``seed``) while producing identical provenance metadata.

    Args:
        scene_cfg: Base scene configuration dictionary (from ``configs/env/color_tray_sorting.json``).
        layout_spec: Dictionary describing the episode's initial state. Accepted keys:
            - ``layout`` (str, e.g., ``"red-green-blue"``) or ``slot_colors`` (list of 3 colors)
            - ``seed`` (int, default ``42``)
            - Optional ``cube_xy_m`` (dict mapping ``"red"``, ``"green"``, ``"blue"`` to ``[x_m, y_m]``)
            - Optional ``red_xy_m`` (2-element ``[x_m, y_m]`` override for single-task red grid)

    Returns:
        Deep-copied scene configuration with updated ``cubes[color]["xy_m"]`` and a complete
        ``layout`` provenance dictionary.
    """
    layout_name = str(layout_spec.get("layout", "red-green-blue"))
    slot_colors = list(layout_spec.get("slot_colors") or layout_name.split("-"))
    seed = int(layout_spec.get("seed", 42))

    nominal_slots = np.asarray(scene_cfg["slot_centers_xy_m"], dtype=float)
    if (
        sorted(slot_colors) != sorted(CUBE_NAMES)
        or nominal_slots.shape != (3, 2)
        or not np.isfinite(nominal_slots).all()
    ):
        raise ValueError("Layout must assign red, green, and blue once across three finite XY slots.")

    jitter_limit = float(scene_cfg["position_jitter_m"])
    if not 0.0 <= jitter_limit <= 0.05:
        raise ValueError("Scene position_jitter_m must lie within [0.0, 0.05] meters.")

    # --- Compute 3x2 slot XY positions according to layout specification mode ---
    if "red_xy_m" in layout_spec and layout_spec["red_xy_m"] is not None:
        red_xy = np.asarray(layout_spec["red_xy_m"], dtype=float)
        nominal_slots = np.asarray(
            [scene_cfg["cubes"][c]["xy_m"] for c in CUBE_NAMES], dtype=float
        )
        if (
            slot_colors != list(CUBE_NAMES)
            or red_xy.shape != (2,)
            or not np.isfinite(red_xy).all()
            or np.any(np.abs(red_xy - nominal_slots[0]) > jitter_limit + 1e-9)
        ):
            raise ValueError(
                "Explicit red_xy_m must stay within nominal red jitter bounds with fixed green/blue."
            )
        slot_positions = nominal_slots.copy()
        slot_positions[0] = red_xy
        offsets = slot_positions - nominal_slots
        generator_name = "explicit_red_xy"
    elif "cube_xy_m" in layout_spec and layout_spec["cube_xy_m"] is not None:
        cube_map = layout_spec["cube_xy_m"]
        slot_positions = np.asarray([cube_map[c] for c in slot_colors], dtype=float)
        if slot_positions.shape != (3, 2) or not np.isfinite(slot_positions).all():
            raise ValueError("cube_xy_m must provide finite 2D world coordinates for each color.")
        offsets = slot_positions - nominal_slots
        if np.any(np.abs(offsets) > jitter_limit + 1e-9):
            raise ValueError("cube_xy_m coordinates exceed configured slot jitter workspace.")
        generator_name = "explicit_cube_xy"
    else:
        rng = np.random.Generator(np.random.PCG64(seed))
        offsets = rng.uniform(-jitter_limit, jitter_limit, size=(3, 2))
        slot_positions = nominal_slots + offsets
        generator_name = "numpy.PCG64"

    resolved = copy.deepcopy(scene_cfg)
    resolved.pop("layouts", None)
    for color, xy in zip(slot_colors, slot_positions):
        resolved["cubes"][color]["xy_m"] = xy.tolist()

    validate_cube_footprints(resolved, slot_positions)

    resolved["layout"] = {
        "id": layout_name,
        "seed": seed,
        "generator": generator_name,
        "slot_colors": slot_colors,
        "slot_centers_xy_m": nominal_slots.tolist(),
        "offsets_xy_m": offsets.tolist(),
        "slot_positions_xy_m": slot_positions.tolist(),
        "cube_xy_m": {c: resolved["cubes"][c]["xy_m"] for c in CUBE_NAMES},
    }
    return resolved


def _extract_group_vector_6d(group_spec: dict[str, Any]) -> np.ndarray:
    """Flatten a manifest group's 3x2 cube XY coordinates into a 6D vector for distance checks."""
    if "positions_xy_m" in group_spec:
        return np.asarray(group_spec["positions_xy_m"], dtype=float).reshape(-1)
    colors = group_spec.get("layout", "red-green-blue").split("-")
    return np.asarray([group_spec["cube_xy_m"][c] for c in colors], dtype=float).reshape(-1)


def build_stratified_red_grid_manifest(
    scene_cfg: dict[str, Any],
    instructions: list[str],
    split_counts: dict[str, int],
    seed: int,
    grid_side: int = 15,
    excluded_groups: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Generate a single-cube stratified grid manifest (e.g., ``red_right`` starter task).

    Constructs a ``grid_side x grid_side`` uniform XY grid around the nominal red-cube center,
    buckets eligible points into 9 (``3 x 3``) spatial regions, and round-robins across regions
    so ``test``, ``validation``, and ``train`` cover the workspace evenly with zero overlap.

    Args:
        scene_cfg: Parsed environment JSON configuration.
        instructions: Task instruction keys (typically ``["red-right"]``).
        split_counts: Desired group counts ``{"test": N_te, "validation": N_val, "train": N_tr}``.
        seed: Integer RNG seed (e.g., ``42019``).
        grid_side: Number of grid points per axis (``>= 3``, e.g., ``15`` -> 225 candidate points).
        excluded_groups: Existing layout groups whose 6D object coordinates must be skipped.

    Returns:
        Serializable manifest dictionary.
    """
    if grid_side < 3:
        raise ValueError("grid_side must be at least 3.")

    rng = np.random.default_rng(seed)
    layout_name = "red-green-blue"
    origin = np.asarray(scene_cfg["cubes"]["red"]["xy_m"], dtype=float)
    radius = float(scene_cfg["position_jitter_m"])

    grid_x, grid_y = np.linspace(origin - radius, origin + radius, grid_side).round(9).T
    excluded_set = {tuple(_extract_group_vector_6d(g).round(9)) for g in excluded_groups}

    regions: list[list[dict[str, Any]]] = [[] for _ in range(9)]
    shuffled_indices = rng.permutation(
        np.array([(i, j) for i in range(grid_side) for j in range(grid_side)])
    )

    for i, j in shuffled_indices:
        red_xy = [float(grid_x[i]), float(grid_y[j])]
        resolved = resolve_sorting_layout(
            scene_cfg, {"layout": layout_name, "seed": seed, "red_xy_m": red_xy}
        )["layout"]
        positions = resolved["slot_positions_xy_m"]
        if tuple(np.asarray(positions).round(9).flat) not in excluded_set:
            region_id = (3 * int(i) // grid_side) * 3 + (3 * int(j) // grid_side)
            regions[region_id].append(
                {
                    "layout": layout_name,
                    "seed": seed,
                    "red_xy_m": red_xy,
                    "positions_xy_m": positions,
                    "cube_xy_m": resolved["cube_xy_m"],
                }
            )

    if sum(map(len, regions)) < sum(split_counts.values()):
        raise ValueError(
            f"Requested {sum(split_counts.values())} layouts, "
            f"but only {sum(map(len, regions))} eligible grid points remain."
        )

    region_order = rng.permutation(9)
    cursor = 0
    groups: dict[str, dict[str, Any]] = {}

    for split in SPLITS:
        for idx in range(split_counts[split]):
            while not regions[region_order[cursor % 9]]:
                cursor += 1
            point = regions[region_order[cursor % 9]].pop()
            groups[f"{split}-red-{idx + 1:03d}"] = point | {"split": split}
            cursor += 1

    return {
        "schema_version": 1,
        "task_type": "language_color_tray_sort",
        "layout_strategy": "stratified_red_grid",
        "seed": seed,
        "red_grid_side": grid_side,
        "grid_spacing_m": 2.0 * radius / (grid_side - 1),
        "instructions": list(instructions),
        "groups": groups,
    }


def build_color_permutation_manifest(
    scene_cfg: dict[str, Any],
    instructions: list[str],
    split_counts: dict[str, int],
    seed: int,
    min_separation_m: float = 0.05,
    excluded_groups: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Generate a full 3-cube color-permutation manifest (e.g., ``sorting_6tasks`` benchmark).

    Cycles uniformly across all ``3! = 6`` slot color permutations while sampling continuous
    XY offsets and enforcing at least ``min_separation_m`` Euclidean distance in 6D position
    space from every previously accepted or excluded layout.

    Args:
        scene_cfg: Parsed environment JSON configuration.
        instructions: Instruction keys to expand per layout (e.g., all 6 color-tray pairs).
        split_counts: Desired group counts ``{"test": N_te, "validation": N_val, "train": N_tr}``.
        seed: Integer RNG seed (e.g., ``42``).
        min_separation_m: Minimum 6D L2 distance in meters between any two layouts.
        excluded_groups: Existing layout groups to avoid.

    Returns:
        Serializable manifest dictionary.
    """
    if not 0.0 < min_separation_m <= 0.2:
        raise ValueError("min_separation_m must lie in (0.0, 0.2] meters.")

    color_perms = list(permutations(COLORS))
    occupied_vectors = [_extract_group_vector_6d(g) for g in excluded_groups]
    groups: dict[str, dict[str, Any]] = {}
    rng = np.random.default_rng(seed)

    for split in SPLITS:
        for idx in range(split_counts[split]):
            colors = color_perms[idx % len(color_perms)]
            layout_name = "-".join(colors)

            for _ in range(10_000):
                pos_seed = int(rng.integers(0, 2**32))
                try:
                    resolved = resolve_sorting_layout(
                        scene_cfg,
                        {"layout": layout_name, "slot_colors": list(colors), "seed": pos_seed},
                    )["layout"]
                except ValueError:
                    continue

                vec = np.asarray(resolved["slot_positions_xy_m"], dtype=float).reshape(-1)
                if all(np.linalg.norm(vec - prev) >= min_separation_m for prev in occupied_vectors):
                    break
            else:
                raise ValueError(
                    f"Could not sample '{split}' layout #{idx + 1} satisfying "
                    f"min_separation_m={min_separation_m} m after 10,000 attempts."
                )

            occupied_vectors.append(vec)
            short_code = "".join(c[0] for c in colors)
            group_id = f"{split}-{short_code}-{1 + idx // len(color_perms):03d}"
            groups[group_id] = {
                "split": split,
                "layout": layout_name,
                "seed": pos_seed,
                "positions_xy_m": resolved["slot_positions_xy_m"],
                "cube_xy_m": resolved["cube_xy_m"],
            }

    return {
        "schema_version": 1,
        "task_type": "language_color_tray_sort",
        "layout_strategy": "color_permutations",
        "seed": seed,
        "minimum_geometry_l2_m": min_separation_m,
        "instructions": list(instructions),
        "groups": groups,
    }
