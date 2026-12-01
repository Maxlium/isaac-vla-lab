"""Live USD articulation inspection and conservative cuRobo URDF + sphere-collision builder.

Module Flow:
    [Live Omniverse Stage (/World/envs/env_0/Robot/*)]
        └── inspect_usd_robot_geometry() -> Extract joint parent/child frames & collider AABBs
                │
                ▼
    [derive_curobo_robot_from_usd()]
        ├── Build URDF kinematic chain (6 revolute arm joints + locked gripper + tcp + carried_cube)
        ├── Cover arm link AABBs with overlapping spheres (cover_aabb_with_spheres)
        ├── Sweep gripper across 37 jaw openings (0..0.72 rad) to cover full finger envelope
        └── Emit cuRobo robot_cfg dictionary + provenance digest
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ..envs.robot import ARM_JOINTS, MIMIC_RATIOS

# Ordered 6-DoF UR5e arm link names for collision-sphere generation
ARM_LINKS: list[str] = [
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
]


def _make_homogeneous_transform(
    position_xyz: list[float] | np.ndarray,
    quat_wxyz: list[float] | np.ndarray,
) -> np.ndarray:
    """Build a ``4x4`` homogeneous transform matrix from translation and ``wxyz`` quaternion.

    Args:
        position_xyz: 3-element local translation ``[x, y, z]`` in meters.
        quat_wxyz: 4-element unit quaternion in USD ``[w, x, y, z]`` order.

    Returns:
        ``np.ndarray`` of shape ``(4, 4)`` with rotation in ``[:3, :3]`` and translation in ``[:3, 3]``.
    """
    matrix = np.eye(4)
    # SciPy Rotation expects xyzw, so move USD's leading scalar w to the end.
    matrix[:3, :3] = Rotation.from_quat([*quat_wxyz[1:], quat_wxyz[0]]).as_matrix()
    matrix[:3, 3] = position_xyz
    return matrix


def _compute_usd_joint_transform(joint_row: dict[str, Any], angle_rad: float = 0.0) -> np.ndarray:
    """Evaluate the parent-to-child link transform ``T_parent_0 * R(axis, q) * inv(T_child_1)``.

    Args:
        joint_row: Extracted USD joint dictionary containing ``pos0``, ``quat0_wxyz``,
            ``pos1``, ``quat1_wxyz``, and optional revolute ``axis`` (``"X"``, ``"Y"``, or ``"Z"``).
        angle_rad: Joint rotation angle in radians around ``axis``. Defaults to ``0.0``.

    Returns:
        ``4x4`` homogeneous transform mapping child-link coordinates into parent-link coordinates.
    """
    frame_0 = _make_homogeneous_transform(joint_row["pos0"], joint_row["quat0_wxyz"])
    frame_1 = _make_homogeneous_transform(joint_row["pos1"], joint_row["quat1_wxyz"])
    motion = np.eye(4)
    if "axis" in joint_row:
        unit_axis = np.eye(3)["XYZ".index(joint_row["axis"])]
        motion[:3, :3] = Rotation.from_rotvec(unit_axis * angle_rad).as_matrix()
    return frame_0 @ motion @ np.linalg.inv(frame_1)


def cover_aabb_with_spheres(
    low_xyz: list[float] | np.ndarray,
    high_xyz: list[float] | np.ndarray,
    max_segment_m: float = 0.025,
) -> list[dict[str, Any]]:
    """Cover an entire 3D axis-aligned bounding box with overlapping bounding spheres.

    Subdivides the AABB along its longest axis into segments of at most ``max_segment_m``
    and places a circumscribing sphere (plus a ``1 mm`` safety margin) around each cell.

    Args:
        low_xyz: Minimum ``[x, y, z]`` corner in link-local meters.
        high_xyz: Maximum ``[x, y, z]`` corner in link-local meters.
        max_segment_m: Maximum cell length along the dominant axis in meters. Defaults to ``0.025``.

    Returns:
        List of ``{"center": [x, y, z], "radius": r_m}`` sphere dictionaries for cuRobo.
    """
    low = np.asarray(low_xyz, dtype=float)
    high = np.asarray(high_xyz, dtype=float)
    assert np.isfinite(low).all() and np.all(high >= low)

    extents = high - low
    dominant_axis = int(extents.argmax())
    num_cells = max(1, math.ceil(extents[dominant_axis] / max_segment_m))

    cell_size = extents.copy()
    cell_size[dominant_axis] /= num_cells
    sphere_radius = float(np.linalg.norm(cell_size / 2.0)) + 0.001

    spheres: list[dict[str, Any]] = []
    for idx in range(num_cells):
        center = (low + high) / 2.0
        center[dominant_axis] = low[dominant_axis] + (idx + 0.5) * cell_size[dominant_axis]
        spheres.append({"center": center.tolist(), "radius": sphere_radius})
    return spheres


def inspect_usd_robot_geometry(env: Any) -> dict[str, Any]:
    """Extract live USD joint attachment frames and enabled collision mesh AABBs from Omniverse.

    Deriving kinematics and collision geometry directly from the instantiated USD stage
    guarantees zero drift between PhysX simulation and cuRobo motion planning.

    Args:
        env: Instantiated Isaac Lab environment containing ``env.scene["robot"]``.

    Returns:
        Dictionary with ``joint_names``, ``body_names``, ``link_paths``, ``initial_q``,
        ``joints`` (USD joint transforms & limits), and ``link_geometry`` (per-body collider AABBs).
    """
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    robot = env.scene["robot"]
    report: dict[str, Any] = {
        "joint_names": robot.joint_names,
        "body_names": robot.body_names,
        "link_paths": robot.root_view.link_paths[0],
        "initial_q": robot.data.joint_pos.torch[0].tolist(),
        "joints": [],
        "link_geometry": {},
    }

    # --- Stage 1: Traverse robot USD joints and extract local anchor frames ---
    for prim in stage.Traverse():
        prim_path = str(prim.GetPath())
        if not prim_path.startswith("/World/envs/env_0/Robot/") or not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        row: dict[str, Any] = {
            "path": prim_path,
            "body0": list(map(str, joint.GetBody0Rel().GetTargets())),
            "body1": list(map(str, joint.GetBody1Rel().GetTargets())),
        }
        for anchor in ("0", "1"):
            row[f"pos{anchor}"] = list(getattr(joint, f"GetLocalPos{anchor}Attr")().Get())
            quat = getattr(joint, f"GetLocalRot{anchor}Attr")().Get()
            row[f"quat{anchor}_wxyz"] = [quat.GetReal(), *quat.GetImaginary()]

        if prim.IsA(UsdPhysics.RevoluteJoint):
            rev = UsdPhysics.RevoluteJoint(prim)
            row.update(
                axis=rev.GetAxisAttr().Get(),
                limits_deg=[rev.GetLowerLimitAttr().Get(), rev.GetUpperLimitAttr().Get()],
            )
        report["joints"].append(row)

    # --- Stage 2: Extract link-local AABBs for every enabled collision mesh ---
    xform_cache = UsdGeom.XformCache()
    for body_name, link_path in zip(robot.body_names, report["link_paths"]):
        body_prim = stage.GetPrimAtPath(link_path)
        collider_aabbs: list[dict[str, Any]] = []
        for prim in Usd.PrimRange(body_prim, Usd.TraverseInstanceProxies()):
            if (
                not prim.HasAPI(UsdPhysics.CollisionAPI)
                or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            ):
                continue
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            prim_to_body = np.asarray(
                xform_cache.GetLocalToWorldTransform(prim)
                * xform_cache.GetLocalToWorldTransform(body_prim).GetInverse()
            )
            vertices_b = (np.column_stack((points, np.ones(len(points)))) @ prim_to_body)[:, :3]
            collider_aabbs.append(
                {
                    "path": str(prim.GetPath()),
                    "min": vertices_b.min(axis=0).tolist(),
                    "max": vertices_b.max(axis=0).tolist(),
                }
            )
        report["link_geometry"][body_name] = collider_aabbs

    return report


def derive_curobo_robot_from_usd(
    env: Any,
    runtime_dir: Path,
    report: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate a temporary URDF and cuRobo collision-sphere model from the live USD robot.

    Args:
        env: Active Isaac Lab environment containing ``env.scene["robot"]``.
        runtime_dir: Temporary per-episode directory where ``ur_robotiq.urdf`` and
            ``robot-config.json`` are written.
        report: Mutable episode report dictionary updated with ``planner_description``
            and ``robot_metadata``.

    Returns:
        Tuple ``(usd_description, curobo_robot_cfg)`` where ``usd_description`` contains
        extracted link collider geometry and ``curobo_robot_cfg`` is ready for
        ``MotionGenConfig.load_from_robot_config`` or ``CudaRobotModelConfig``.
    """
    description = inspect_usd_robot_geometry(env)
    path_to_name = dict(zip(description["link_paths"], description["body_names"]))
    valid_joints = [j for j in description["joints"] if j["body0"] and j["body1"]]

    # --- Stage 1: Construct URDF kinematic tree with TCP and carried-object frames ---
    urdf_root = ET.Element("robot", name="ur5e_robotiq85_from_usd")
    for link_name in description["body_names"] + ["tcp", "carried_cube"]:
        ET.SubElement(urdf_root, "link", name=link_name)

    def add_urdf_joint(
        name: str,
        parent: str,
        child: str,
        matrix: np.ndarray,
        joint_type: str = "fixed",
        axis: np.ndarray | None = None,
        limits_rad: np.ndarray | None = None,
    ) -> None:
        joint_el = ET.SubElement(urdf_root, "joint", name=name, type=joint_type)
        ET.SubElement(joint_el, "parent", link=parent)
        ET.SubElement(joint_el, "child", link=child)
        rpy = Rotation.from_matrix(matrix[:3, :3]).as_euler("xyz")
        ET.SubElement(
            joint_el,
            "origin",
            xyz=" ".join(map(str, matrix[:3, 3])),
            rpy=" ".join(map(str, rpy)),
        )
        if axis is not None and limits_rad is not None:
            ET.SubElement(joint_el, "axis", xyz=" ".join(map(str, axis)))
            ET.SubElement(
                joint_el,
                "limit",
                lower=str(limits_rad[0]),
                upper=str(limits_rad[1]),
                effort="150",
                velocity="1.5",
            )

    for joint_row in valid_joints:
        joint_name = joint_row["path"].split("/")[-1]
        parent_link = path_to_name[joint_row["body0"][0]]
        child_link = path_to_name[joint_row["body1"][0]]
        if joint_name in ARM_JOINTS:
            # Split USD's two-anchor joint into a revolute parent anchor + fixed child offset.
            virtual_link = f"{joint_name}_frame"
            ET.SubElement(urdf_root, "link", name=virtual_link)
            add_urdf_joint(
                joint_name,
                parent_link,
                virtual_link,
                _make_homogeneous_transform(joint_row["pos0"], joint_row["quat0_wxyz"]),
                joint_type="revolute",
                axis=np.eye(3)["XYZ".index(joint_row["axis"])],
                limits_rad=np.radians(joint_row["limits_deg"]),
            )
            add_urdf_joint(
                f"{joint_name}_child_offset",
                virtual_link,
                child_link,
                np.linalg.inv(
                    _make_homogeneous_transform(joint_row["pos1"], joint_row["quat1_wxyz"])
                ),
            )
        else:
            add_urdf_joint(
                f"{joint_name}_{child_link}_locked_open",
                parent_link,
                child_link,
                _compute_usd_joint_transform(joint_row),
            )

    tcp_transform = np.eye(4)
    tcp_transform[2, 3] = 0.135
    add_urdf_joint("tcp_offset", "base_link_0", "tcp", tcp_transform)
    add_urdf_joint("carried_cube_collision_only", "tcp", "carried_cube", np.eye(4))

    ET.indent(urdf_root)
    urdf_path = runtime_dir / "ur_robotiq.urdf"
    ET.ElementTree(urdf_root).write(urdf_path, encoding="unicode", xml_declaration=True)

    # --- Stage 2: Generate conservative collision spheres for arm and swept gripper ---
    spheres: dict[str, list[dict[str, Any]]] = {}
    for arm_link in ARM_LINKS:
        assert description["link_geometry"][arm_link], f"Missing collider for {arm_link}"
        spheres[arm_link] = [
            sphere
            for shape in description["link_geometry"][arm_link]
            for sphere in cover_aabb_with_spheres(shape["min"], shape["max"])
        ]

    # Sweep master finger_joint across 37 positions in [0, 0.72] rad to capture each
    # gripper component's full motion volume without filling the gap between the fingers.
    gripper_paths = {p for p in path_to_name if "/Gripper/" in p}
    all_points: list[np.ndarray] = []
    component_points: dict[tuple[str, int], list[np.ndarray]] = {}
    base_gripper_path = next(p for p in gripper_paths if path_to_name[p] == "base_link_0")

    for jaw_angle in np.linspace(0.0, 0.72, 37):
        link_transforms: dict[str, np.ndarray] = {base_gripper_path: np.eye(4)}
        while len(link_transforms) < len(gripper_paths):
            prev_count = len(link_transforms)
            for joint_row in valid_joints:
                parent_p, child_p = joint_row["body0"][0], joint_row["body1"][0]
                if (
                    parent_p in link_transforms
                    and child_p in gripper_paths
                    and child_p not in link_transforms
                ):
                    j_name = joint_row["path"].split("/")[-1]
                    ratio = 1.0 if j_name == "finger_joint" else MIMIC_RATIOS.get(j_name, 0.0)
                    link_transforms[child_p] = link_transforms[
                        parent_p
                    ] @ _compute_usd_joint_transform(joint_row, float(jaw_angle) * ratio)
            assert len(link_transforms) > prev_count, "Disconnected gripper kinematic tree"

        for body_path, body_tf in link_transforms.items():
            b_name = path_to_name[body_path]
            for shape_idx, shape in enumerate(description["link_geometry"][b_name]):
                corners = np.array(list(itertools.product(*zip(shape["min"], shape["max"]))))
                pts = (np.column_stack((corners, np.ones(8))) @ body_tf.T)[:, :3]
                all_points.extend(pts)
                component_points.setdefault((b_name, shape_idx), []).extend(pts)

    stacked_pts = np.asarray(all_points)
    env_min = (stacked_pts.min(axis=0) - 0.005).tolist()
    env_max = (stacked_pts.max(axis=0) + 0.005).tolist()

    spheres["base_link_0"] = [
        sphere
        for pts in component_points.values()
        for sphere in cover_aabb_with_spheres(
            np.asarray(pts).min(axis=0) - 0.005,
            np.asarray(pts).max(axis=0) + 0.005,
        )
    ]
    # Negative radius disables carried-object collision until an object is physically grasped.
    spheres["carried_cube"] = [{"center": [0.0, 0.0, 0.0], "radius": -1.0}]

    self_collision_ignore = {
        "shoulder_link": ["upper_arm_link"],
        "upper_arm_link": ["forearm_link"],
        "forearm_link": ["wrist_1_link", "wrist_2_link", "wrist_3_link"],
        "wrist_1_link": ["wrist_2_link", "wrist_3_link", "base_link_0"],
        "wrist_2_link": ["wrist_3_link", "base_link_0"],
        "wrist_3_link": ["base_link_0", "carried_cube"],
        "base_link_0": ["carried_cube"],
    }

    kinematics_cfg = {
        "urdf_path": str(urdf_path),
        "base_link": "base_link",
        "ee_link": "tcp",
        "link_names": [*ARM_LINKS, "base_link_0", "tcp", "carried_cube"],
        "collision_link_names": list(spheres),
        "collision_spheres": spheres,
        "collision_sphere_buffer": 0.0,
        "self_collision_ignore": self_collision_ignore,
        "self_collision_buffer": {link: 0.0 for link in spheres},
        "mesh_link_names": [],
        "load_meshes": False,
        "cspace": {
            "joint_names": ARM_JOINTS,
            "retract_config": [
                description["initial_q"][description["joint_names"].index(j)] for j in ARM_JOINTS
            ],
            "null_space_weight": [1.0] * 6,
            "cspace_distance_weight": [1.0] * 6,
            "max_jerk": 100.0,
            "max_acceleration": 2.0,
            "position_limit_clip": 0.02,
        },
    }

    planner_summary = {
        "sha256": hashlib.sha256(urdf_path.read_bytes()).hexdigest(),
        "derivation": "USD parent_joint_frame * axis_rotation(q) * inverse(child_joint_frame)",
        "gripper_envelope_min": env_min,
        "gripper_envelope_max": env_max,
        "gripper_samples": 37,
        "collision_spheres": sum(map(len, spheres.values())),
        "gripper_swept_components": len(component_points),
        "collision_model_revision": 2,
        "base_mount_geometry_excluded": True,
        "self_collision_ignore": self_collision_ignore,
    }
    description["planner_description"] = planner_summary | {"urdf_path": str(urdf_path)}
    report["planner_description"] = planner_summary
    report["robot_metadata"] = env.cfg.get_ep_meta()

    curobo_robot_cfg = {"robot_cfg": {"kinematics": kinematics_cfg}}
    (runtime_dir / "robot-config.json").write_text(
        json.dumps(curobo_robot_cfg, indent=2) + "\n", encoding="utf-8"
    )
    return description, curobo_robot_cfg
