"""Isaac Lab scene construction, contact filtering, and physical grasp/placement metrics.

Module Flow:
    [make_sorting_env_cfg()]
        ├── Clone TabletopRobotSceneCfg (UR5e + Robotiq 2F-85 on 0.75m table)
        ├── Spawn 3 dynamic rigid cubes (red, green, blue; 4cm, 50g, mu=1.0)
        ├── Spawn left & right 5-box static sorting trays (24x24cm inner opening)
        ├── Attach arm_contact, hand_contact & per-finger world_* filtered contact sensors
        └── Attach dual RGB cameras (front + wrist) and 6-DoF absolute joint action interface

    [Physical Scoring (Ground Truth — Restricted to Expert & Evaluator)]
        ├── target_grasp_metrics()  -> Verify >= 12cm lift, <= 6cm TCP dist, jaw gap & speed
        ├── placement_metrics()     -> Verify all 8 rotated cube corners inside tray, on floor,
        │                              gripper open, TCP retreated >= 10cm & non-targets undisturbed
        └── finger_world_contact()  -> Measure peak N force on table/trays/non-target cubes
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import numpy as np
import torch
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import clone, configclass
from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms

from ...envs.cameras import attach_dual_cameras
from ...envs.robot import (
    ARM_JOINTS,
    FINGERS,
    RobotiqBaseEnvCfg,
    TabletopRobotSceneCfg,
    jaw_gap_m,
    measurable_robot_state,
    tcp_pose_b,
)
from ...envs.state import quaternion_geodesic_angle, reset_scene_to_defaults
from .layouts import CUBE_NAMES


def active_cube_scene_key(env: Any, *, use_requested_goal: bool = False) -> str:
    """Resolve the scene asset name (``"cube"``, ``"cube_green"``, ``"cube_blue"``) for a cube.

    Args:
        env: Active sorting environment holding ``env.instruction["color"]`` and ``env.execute_color``.
        use_requested_goal: ``True`` resolves the language-requested goal cube (used for scoring);
            ``False`` resolves the currently actuated target cube.

    Returns:
        Scene rigid-object key string.
    """
    color = env.instruction["color"] if use_requested_goal else env.execute_color
    return CUBE_NAMES[color]


def target_cube_pose_b(env: Any) -> torch.Tensor:
    """Transform the world ground-truth pose of ``env.execute_color`` into ``robot_base`` frame.

    Args:
        env: Active sorting environment containing ``robot`` and the target cube rigid body.

    Returns:
        Float tensor of shape ``(N, 7)`` in ``robot_base`` coordinates: ``[x, y, z, qx, qy, qz, qw]``.
    """
    root_pose_w = env.scene["robot"].data.root_pose_w.torch
    cube_pose_w = env.scene[active_cube_scene_key(env)].data.root_pose_w.torch
    pos_b, quat_b = subtract_frame_transforms(
        root_pose_w[:, :3], root_pose_w[:, 3:], cube_pose_w[:, :3], cube_pose_w[:, 3:]
    )
    return torch.cat((pos_b, quat_b), dim=-1)


def target_grasp_metrics(env: Any, initial_cube_z_b: float) -> dict[str, Any]:
    """Evaluate whether the target cube is physically held off the table prior to lateral transfer.

    Args:
        env: Active sorting environment after lifting the gripper.
        initial_cube_z_b: Pre-grasp Z height (meters in ``robot_base``) of the target cube center.

    Returns:
        Dictionary with ``cube_lift_m``, ``cube_tcp_distance_m``, ``cube_speed_m_s``,
        ``jaw_gap_m``, ``master_joint_rad``, and boolean ``held``.
    """
    robot = env.scene["robot"]
    cube = env.scene[active_cube_scene_key(env)]

    cube_b = target_cube_pose_b(env)[0, :3]
    tcp_b = tcp_pose_b(env)[0, :3]

    lift_m = float(cube_b[2].item()) - initial_cube_z_b
    tcp_dist_m = float((cube_b - tcp_b).norm().item())
    speed_m_s = float(cube.data.root_lin_vel_w.torch[0].norm().item())
    gap = jaw_gap_m(env)
    master_rad = float(
        robot.data.joint_pos.torch[0, robot.joint_names.index("finger_joint")].item()
    )

    held = (
        lift_m >= 0.12
        and tcp_dist_m <= 0.06
        and speed_m_s <= 0.2
        and 0.008 <= gap <= 0.065
    )
    return {
        "cube_lift_m": lift_m,
        "cube_tcp_distance_m": tcp_dist_m,
        "cube_speed_m_s": speed_m_s,
        "jaw_gap_m": gap,
        "master_joint_rad": master_rad,
        "held": held,
    }


def _single_tray_box_parts(
    tray_spec: dict[str, Any],
    table_top_z_m: float,
) -> dict[str, tuple[list[float], list[float]]]:
    """Decompose one open-top rectangular sorting tray into 5 static collision cuboids."""
    cx, cy = tray_spec["center_xy_m"]
    inner_w, inner_d = tray_spec["inner_size_m"]
    wall_t = tray_spec["wall_thickness_m"]
    wall_h = tray_spec["wall_height_m"]
    bottom_t = tray_spec["bottom_thickness_m"]
    floor_z = table_top_z_m + bottom_t

    return {
        "tray_bottom": (
            [inner_w + 2 * wall_t, inner_d + 2 * wall_t, bottom_t],
            [cx, cy, table_top_z_m + bottom_t / 2.0],
        ),
        "tray_left": (
            [wall_t, inner_d + 2 * wall_t, wall_h],
            [cx - inner_w / 2.0 - wall_t / 2.0, cy, floor_z + wall_h / 2.0],
        ),
        "tray_right": (
            [wall_t, inner_d + 2 * wall_t, wall_h],
            [cx + inner_w / 2.0 + wall_t / 2.0, cy, floor_z + wall_h / 2.0],
        ),
        "tray_front": (
            [inner_w, wall_t, wall_h],
            [cx, cy - inner_d / 2.0 - wall_t / 2.0, floor_z + wall_h / 2.0],
        ),
        "tray_back": (
            [inner_w, wall_t, wall_h],
            [cx, cy + inner_d / 2.0 + wall_t / 2.0, floor_z + wall_h / 2.0],
        ),
    }


def tray_boxes(settings: dict[str, Any]) -> dict[str, tuple[list[float], list[float]]]:
    """Return ``{part_name: (dims_xyz_m, center_xyz_w_m)}`` for left and right trays.

    Shared between PhysX scene construction and cuRobo obstacle world generation.
    """
    return {
        f"{side}_{part_name}": box
        for side, side_spec in settings["trays"].items()
        for part_name, box in _single_tray_box_parts(
            settings["tray"] | side_spec, settings["table_top_z_m"]
        ).items()
    }


@configclass
class SortingSceneCfg(TabletopRobotSceneCfg):
    """Tabletop scene template with a default 4 cm, 50 g dynamic cube asset."""

    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.04, 0.04, 0.04),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            mass_props=sim_utils.MassCfg(mass=0.05),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0, dynamic_friction=1.0
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.05, 0.05)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.772)),
    )


@configclass
class SortingObservationsCfg:
    """Policy observation group exposing only the 7D measurable joint state (no object truth)."""

    @configclass
    class Policy(ObservationGroupCfg):
        robot_state = ObservationTermCfg(func=measurable_robot_state)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy = Policy()


@configclass
class SortingEnvCfg(RobotiqBaseEnvCfg):
    """Isaac Lab environment configuration for 3-cube language-conditioned tray sorting."""

    env_name: str = "UR5e-Robotiq-Sorting-v1"
    scene = SortingSceneCfg(num_envs=1, env_spacing=2.5)
    observations = SortingObservationsCfg()

    def get_ep_meta(self) -> dict[str, Any]:
        """Return sorting episode metadata matching the recorded HDF5 schema."""
        meta = super().get_ep_meta()
        meta.update(
            task="language_color_tray_sort",
            dataset_schema_version=1,
            cube_size_m=0.04,
            cube_mass_kg=0.05,
        )
        return meta


def make_sorting_env_cfg(
    device: str,
    runtime_dir: Path,
    settings: dict[str, Any],
) -> SortingEnvCfg:
    """Build a complete ``SortingEnvCfg`` populated with cubes, trays, contact sensors, and cameras.

    Args:
        device: Physics simulation device (e.g., ``"cpu"``).
        runtime_dir: Temporary runtime directory for simulation logs.
        settings: Resolved scene settings dictionary.

    Returns:
        Ready-to-instantiate ``SortingEnvCfg``.
    """
    cfg = SortingEnvCfg()
    cfg.sim.device = device
    cfg.sim.log_dir = str(runtime_dir / "runtime")
    cfg.recorders = {}

    cfg.decimation = round(settings["control_dt_s"] / cfg.sim.dt)
    if not np.isclose(cfg.decimation * cfg.sim.dt, settings["control_dt_s"]):
        raise ValueError("control_dt_s must be an exact integer multiple of physics dt (0.01 s).")
    cfg.sim.render_interval = cfg.decimation

    # --- Spawn red, green, and blue dynamic rigid cubes ---
    cube_template = clone(cfg.scene.cube)
    for color, spec in settings["cubes"].items():
        cube_cfg = clone(cube_template)
        cube_cfg.prim_path = "{ENV_REGEX_NS}/" + ("Cube" if color == "red" else f"Cube_{color}")
        cube_cfg.init_state.pos = (*spec["xy_m"], settings["table_top_z_m"] + 0.022)
        cube_cfg.spawn.visual_material.diffuse_color = tuple(spec["color"])
        setattr(cfg.scene, CUBE_NAMES[color], cube_cfg)

    # --- Configure 6-DoF absolute joint-position arm action while keeping TCP offset metadata ---
    tcp_geometry = cfg.actions.arm
    cfg.actions.arm = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=ARM_JOINTS,
        preserve_order=True,
        use_default_offset=False,
    )
    cfg.actions.arm.body_name = tcp_geometry.body_name
    cfg.actions.arm.body_offset = tcp_geometry.body_offset
    cfg.scene.robot.spawn.activate_contact_sensors = True

    # --- Spawn static left & right sorting tray cuboids ---
    for box_name, (dims, center_xyz) in tray_boxes(settings).items():
        setattr(
            cfg.scene,
            box_name,
            AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/" + box_name,
                spawn=sim_utils.CuboidCfg(
                    size=tuple(dims),
                    collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.62, 0.57)),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(center_xyz)),
            ),
        )

    # --- Attach arm, hand, and per-finger partner-filtered contact sensors ---
    cfg.scene.arm_contact = ContactSensorCfg(
        prim_path=(
            "{ENV_REGEX_NS}/Robot/"
            "(shoulder_link|upper_arm_link|forearm_link|wrist_1_link|wrist_2_link|wrist_3_link)"
        ),
        history_length=cfg.decimation,
    )
    cfg.scene.hand_contact = ContactSensorCfg(
        prim_path=(
            "{ENV_REGEX_NS}/Robot/Gripper/Robotiq_2F_85/"
            "(base_link|left_outer_knuckle|right_outer_knuckle|left_outer_finger|"
            "right_outer_finger|left_inner_finger|right_inner_finger|"
            "left_inner_knuckle|right_inner_knuckle)"
        ),
        history_length=cfg.decimation,
    )

    filter_exprs = (
        ["{ENV_REGEX_NS}/Table"]
        + ["{ENV_REGEX_NS}/" + name for name in tray_boxes(settings)]
        + ["{ENV_REGEX_NS}/" + ("Cube" if c == "red" else f"Cube_{c}") for c in CUBE_NAMES]
    )
    for finger_name in FINGERS:
        setattr(
            cfg.scene,
            f"world_{finger_name}",
            ContactSensorCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/Gripper/Robotiq_2F_85/{finger_name}",
                filter_prim_paths_expr=filter_exprs,
                history_length=cfg.decimation,
                track_friction_forces=True,
            ),
        )

    attach_dual_cameras(cfg.scene, settings)
    cfg.events.reset_scene.func = reset_scene_to_defaults
    cfg.events.reset_scene.params = {}
    return cfg


def finger_world_contact(env: Any, allow_target_cube: bool) -> float:
    """Measure peak combined normal + friction force (N) between fingers and forbidden objects.

    Args:
        env: Active sorting environment with ``world_<finger>`` contact sensors.
        allow_target_cube: When ``True``, contact with ``env.execute_color`` is exempted while
            table, tray walls/floors, and non-target cubes remain strictly monitored.

    Returns:
        Maximum resultant force in Newtons across all 4 fingers and physics substeps.
    """
    peak_force_n = 0.0
    target_partner_idx = (
        1 + len(tray_boxes(env.settings)) + list(CUBE_NAMES).index(env.execute_color)
    )

    for finger_name in FINGERS:
        sensor_data = env.scene[f"world_{finger_name}"].data
        normal = sensor_data.normal_force_matrix_w_history
        friction = sensor_data.friction_force_matrix_w_history
        if normal is None or friction is None:
            raise RuntimeError("Per-partner finger/world contact force matrices are unavailable.")

        forces = (normal.torch + friction.torch).norm(dim=-1)
        if allow_target_cube:
            kept_cols = [i for i in range(forces.shape[-1]) if i != target_partner_idx]
            forces = forces[..., kept_cols]
        peak_force_n = max(peak_force_n, float(forces.max().item()))

    return peak_force_n


def track_non_targets(env: Any) -> dict[str, float]:
    """Update cumulative peak displacement and rotation of non-requested cubes over an episode.

    Retains the running maximum so nudging a non-target cube and pushing it back still counts
    as a disturbance violation.

    Args:
        env: Active sorting environment holding ``env.settled_cube_poses`` and ``env.instruction``.

    Returns:
        Dictionary ``{"max_displacement_m": float, "max_rotation_rad": float}``.
    """
    if not hasattr(env, "settled_cube_poses"):
        return {"max_displacement_m": 0.0, "max_rotation_rad": 0.0}

    for color, initial_pose in env.settled_cube_poses.items():
        if color == env.instruction["color"]:
            continue
        current_pose = env.scene[CUBE_NAMES[color]].data.root_pose_w.torch[0]
        disp_m = float((current_pose[:3] - initial_pose[:3]).norm().item())
        rot_rad = float(
            quaternion_geodesic_angle(
                current_pose[3:].unsqueeze(0), initial_pose[3:].unsqueeze(0)
            ).item()
        )
        env.non_target_max_displacement = max(env.non_target_max_displacement, disp_m)
        env.non_target_max_rotation = max(env.non_target_max_rotation, rot_rad)

    return {
        "max_displacement_m": float(env.non_target_max_displacement),
        "max_rotation_rad": float(env.non_target_max_rotation),
    }


def placement_metrics(
    env: Any,
    settings: dict[str, Any],
    release_tcp_w: torch.Tensor,
) -> dict[str, Any]:
    """Evaluate single-step physical placement criteria for the requested goal cube and tray.

    Requires all 8 rotated corners of the goal cube to lie inside the destination tray's
    inner margin, resting on the tray floor, gripper opened, TCP retreated >= 10 cm from
    ``release_tcp_w``, cube linear/angular speeds below threshold, and non-targets undisturbed.
    Episode success requires ``instantaneous_success == True`` for ``stable_steps`` (10) consecutive ticks.

    Args:
        env: Active sorting environment.
        settings: Scene configuration dictionary.
        release_tcp_w: World XYZ tensor ``(3,)`` in meters where gripper release commenced.

    Returns:
        Detailed metrics dictionary including boolean ``instantaneous_success``.
    """
    goal_cube = env.scene[active_cube_scene_key(env, use_requested_goal=True)]
    robot = env.scene["robot"]
    cube_pose_w = goal_cube.data.root_pose_w.torch[0]

    # Transform all 8 local cube corners into world coordinates to catch rotated edge overhangs.
    rot_mat = matrix_from_quat(cube_pose_w[3:].unsqueeze(0))[0]
    half_size = settings["cube_size_m"] / 2.0
    local_corners = cube_pose_w.new_tensor(list(itertools.product([-half_size, half_size], repeat=3)))
    world_corners = local_corners @ rot_mat.T + cube_pose_w[:3]
    low_xyz, high_xyz = world_corners.min(dim=0).values, world_corners.max(dim=0).values

    tray_cfg = dict(settings["tray"]) | settings["trays"][env.instruction["tray"]]
    thresh = settings["success"]
    tray_center_xy = cube_pose_w.new_tensor(tray_cfg["center_xy_m"])
    tray_inner_xy = cube_pose_w.new_tensor(tray_cfg["inner_size_m"])

    inside_tray = bool(
        (
            (low_xyz[:2] >= tray_center_xy - tray_inner_xy / 2.0 + thresh["inner_margin_m"])
            & (high_xyz[:2] <= tray_center_xy + tray_inner_xy / 2.0 - thresh["inner_margin_m"])
        ).all()
    )

    tray_floor_z = settings["table_top_z_m"] + tray_cfg["bottom_thickness_m"]
    bottom_error_m = float(low_xyz[2].item()) - tray_floor_z

    master_joint_rad = float(measurable_robot_state(env)[0, -1].item())
    current_tcp_w = tcp_pose_b(env)[0, :3] + robot.data.root_pos_w.torch[0]
    retreat_m = float((current_tcp_w - release_tcp_w).norm().item())

    lin_speed = float(goal_cube.data.root_lin_vel_w.torch[0].norm().item())
    ang_speed = float(goal_cube.data.root_ang_vel_w.torch[0].norm().item())

    checks = {
        "inside_tray": inside_tray,
        "on_floor": abs(bottom_error_m) <= thresh["floor_tolerance_m"],
        "released": abs(master_joint_rad) <= thresh["open_master_max_rad"],
        "retreated": retreat_m >= thresh["retreat_min_m"],
        "stable_velocity": (
            lin_speed < thresh["linear_speed_max_m_s"]
            and ang_speed < thresh["angular_speed_max_rad_s"]
        ),
        "non_targets_undisturbed": (
            env.non_target_max_displacement <= settings["non_target_max_displacement_m"]
            and env.non_target_max_rotation <= settings["non_target_max_rotation_rad"]
        ),
    }

    return {
        **checks,
        "instantaneous_success": all(checks.values()),
        "bottom_error_m": bottom_error_m,
        "master_joint_rad": master_joint_rad,
        "retreat_m": retreat_m,
        "cube_linear_speed_m_s": lin_speed,
        "cube_angular_speed_rad_s": ang_speed,
        "cube_position_w_m": cube_pose_w[:3].tolist(),
    }
