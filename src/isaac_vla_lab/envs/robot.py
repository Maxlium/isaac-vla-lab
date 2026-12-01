"""UR5e + Robotiq 2F-85 articulation configuration, gripper dynamics, and kinematics helpers.

Module Flow:
    [USD Asset Wrapper: assets/ur7e_robotiq85.usda]
        └── make_robotiq_cfg()       -> Configure PhysX articulation, active master joint & passive mimic joints
                │
                ▼
    [Tabletop Base Environment: RobotiqBaseEnvCfg]
        ├── RampedGripperAction      -> Map binary {+1, -1} command to {0.0, 0.72} rad at <= 0.5 rad/s
        ├── measurable_robot_state() -> Read [N, 7] joint angles (6 arm + finger_joint) for VLA policy
        ├── tcp_pose_b()             -> Compute [N, 7] base-frame TCP pose (base_link_0 + 0.135m +Z offset)
        └── jaw_gap_m()              -> Measure physical distance (m) between left/right inner finger pads
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedEnvCfg
from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointPositionAction
from isaaclab.managers import EventTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import clone, configclass
from isaaclab.utils.math import combine_frame_transforms, quat_apply, subtract_frame_transforms
from isaaclab.visualizers import VisualizerCfg
from isaaclab_assets import UR10e_ROBOTIQ_2F_85_CFG
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

# Local USD overlay mounting the Robotiq 2F-85 gripper onto the Omniverse UR5e robot
ROBOTIQ_ASSET: Path = Path(__file__).resolve().parent / "assets" / "ur7e_robotiq85.usda"
ROBOT_USD: str = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
    "Assets/Isaac/6.2/Isaac/Robots/UniversalRobots/ur5e/ur5e.usd"
)

# Canonical 6-DoF UR arm joint order shared across observations, actions, cuRobo, and LeRobot
ARM_JOINTS: list[str] = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

# Robotiq 2F-85 finger link names used for selective contact filtering
FINGERS: list[str] = [
    "left_inner_finger",
    "right_inner_finger",
    "left_outer_finger",
    "right_outer_finger",
]

# Passive Robotiq joints coupled to 'finger_joint' via USD PhysX mimic constraints
MIMIC_RATIOS: dict[str, float] = {
    "right_outer_knuckle_joint": 1.0,
    "left_inner_finger_joint": -1.0,
    "right_inner_finger_joint": 1.0,
    "left_inner_finger_knuckle_joint": -1.0,
    "right_inner_finger_knuckle_joint": -1.0,
}

# Local coordinates (m) on each inner finger link representing the opposing grasp pad centers
PAD_POINTS: dict[str, tuple[float, float, float]] = {
    "left_inner_finger": (0.0, -0.043548424, 0.132),
    "right_inner_finger": (0.0, 0.043548424, 0.132),
}


def make_robotiq_cfg() -> Any:
    """Create the Isaac Lab articulation configuration for UR5e + Robotiq 2F-85.

    Only the master ``finger_joint`` receives active PD drive commands; all dependent
    knuckle and finger joints have zero stiffness/damping so they follow USD PhysX
    mimic constraints without actuator competition.

    Returns:
        Configured ``ArticulationCfg`` instance placed at world ``(-0.5, 0.0, 0.75)`` m
        (flush with the tabletop surface ``z = 0.75`` m, facing world ``+X``).
    """
    # Reuse the upstream UR+Robotiq template structure and override its USD path with our UR5e wrapper.
    cfg = clone(UR10e_ROBOTIQ_2F_85_CFG)
    cfg.prim_path = "{ENV_REGEX_NS}/Robot"
    cfg.spawn.usd_path = str(ROBOTIQ_ASSET)
    cfg.spawn.variants = {"Physics": "PhysX", "Gripper": "Robotiq_2f_85", "Sensor": "None"}
    cfg.articulation_root_prim_path = "/root_joint"
    cfg.spawn.articulation_props = [
        PhysxArticulationCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=64,
            solver_velocity_iteration_count=4,
        )
    ]

    # Mount robot base on the table surface (z = 0.75 m) at x = -0.5 m facing +X.
    cfg.init_state.pos = (-0.5, 0.0, 0.75)
    cfg.init_state.joint_pos["shoulder_pan_joint"] = 0.0

    # Replace template gripper actuators so only the master joint is actively driven.
    for actuator_name in ("gripper_drive", "gripper_finger", "gripper_passive"):
        del cfg.actuators[actuator_name]

    cfg.actuators["gripper_drive"] = ImplicitActuatorCfg(
        joint_names_expr=["finger_joint"],
        joint_effort_limit=10.0,
        stiffness=3.0,
        damping=0.05,
        armature=0.0001,
    )
    cfg.actuators["gripper_passive"] = ImplicitActuatorCfg(
        joint_names_expr=list(MIMIC_RATIOS),
        joint_effort_limit=0.0,
        stiffness=0.0,
        damping=0.0,
        armature=0.0001,
    )
    return cfg


class RampedGripperAction(BinaryJointPositionAction):
    """Rate-limited binary gripper action preserving external ``+1`` / ``-1`` commands.

    Maps ``+1.0`` (open) to ``0.0 rad`` and ``-1.0`` (close) to ``0.72 rad`` on
    ``finger_joint``, clamping the target change per control tick to ``0.5 rad/s * step_dt``
    for stable PhysX contact resolution.
    """

    def process_actions(self, actions: torch.Tensor) -> None:
        """Convert binary commands into rate-limited master joint position targets.

        Args:
            actions: Float tensor of shape ``(N, 1)`` containing ``+1.0`` (open) or
                ``-1.0`` (close) for each parallel environment.
        """
        previous_target = self._processed_actions.clone()
        super().process_actions(actions)
        max_step_delta = 0.5 * self._env.step_dt
        self._processed_actions[:] = previous_target + (
            self._processed_actions - previous_target
        ).clamp(-max_step_delta, max_step_delta)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Clear ramped target state to open (``0.0 rad``) at episode boundaries.

        Args:
            env_ids: Environment indices to reset, or ``None`` to reset all environments.
        """
        super().reset(env_ids)
        if env_ids is None:
            self._processed_actions.zero_()
        else:
            self._processed_actions[env_ids] = 0.0


@configclass
class RobotiqTaskSpaceActionsCfg:
    """Reference task-space IK + ramped binary gripper action configuration.

    Task environments override ``arm`` with 6-DoF ``JointPositionActionCfg`` for native
    joint-space control while reusing this DLS IK definition for local Cartesian motions
    and preserving ``body_name="base_link_0"`` + ``+0.135 m`` TCP Z-offset metadata.
    """

    arm = mdp.DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=ARM_JOINTS,
        body_name="base_link_0",
        body_offset=mdp.DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=(0.0, 0.0, 0.135)),
        controller=DifferentialIKControllerCfg(
            command_type="pose", use_relative_mode=False, ik_method="dls"
        ),
    )
    gripper = mdp.BinaryJointPositionActionCfg(
        class_type=RampedGripperAction,
        asset_name="robot",
        joint_names=["finger_joint"],
        open_command_expr={"finger_joint": 0.0},
        close_command_expr={"finger_joint": 0.72},
    )


@configclass
class TabletopRobotSceneCfg(InteractiveSceneCfg):
    """Reusable tabletop manipulation scene foundation (ground, table, UR5e+Robotiq, light).

    New tabletop tasks inherit or clone this scene and attach task-specific rigid objects,
    receptacles, contact sensors, and dual cameras.
    """

    ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())

    # Table box height is 0.75 m centered at z = 0.375 m -> top surface lies at z = 0.75 m.
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(1.6, 1.2, 0.75),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.4, 0.3)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.375)),
    )

    robot = make_robotiq_cfg()

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DistantLightCfg(intensity=3000.0),
    )


@configclass
class DefaultResetEventsCfg:
    """Default Isaac Lab scene reset event term."""

    reset_scene = EventTermCfg(
        func=mdp.reset_scene_to_default,
        mode="reset",
        params={"reset_joint_targets": True},
    )


@configclass
class RobotiqBaseEnvCfg(ManagerBasedEnvCfg):
    """Base single-environment configuration for UR5e + Robotiq tabletop tasks."""

    env_name: str = "UR5e-Robotiq-Tabletop-v1"
    gripper_kind: str = "robotiq"

    scene = TabletopRobotSceneCfg(num_envs=1, env_spacing=2.5)
    actions = RobotiqTaskSpaceActionsCfg()
    events = DefaultResetEventsCfg()

    def __post_init__(self) -> None:
        """Configure default 100 Hz physics timestep and interactive viewer camera."""
        self.seed = 42
        self.sim.dt = 0.01
        self.decimation = 10
        self.sim.render_interval = self.decimation
        self.sim.default_visualizer_cfg = VisualizerCfg(
            eye=(2.5, 2.5, 2.2), lookat=(0.0, 0.0, 0.85)
        )

    def get_ep_meta(self) -> dict[str, Any]:
        """Export hardware, actuator, and control-contract metadata stored in HDF5 files.

        Returns:
            Serializable dictionary containing joint ordering, USD SHA-256 digest,
            physics/control timesteps, and gripper command conventions.
        """
        return {
            "robot_requested": "UR7e",
            "asset_model": "UR5e",
            "robot_source_usd": ROBOT_USD,
            "asset_wrapper_sha256": hashlib.sha256(ROBOTIQ_ASSET.read_bytes()).hexdigest(),
            "mount_in_wrist_xyzw": [0.0, 0.0, 0.0, 0.0, 0.0, 0.7071067812, 0.7071067812],
            "gripper": "NVIDIA Robotiq 2F-85 Physx_Mimic",
            "gripper_kind": "robotiq",
            "arm_joint_names": ARM_JOINTS,
            "gripper_master_joint": "finger_joint",
            "mimic_ratios": MIMIC_RATIOS,
            "gripper_drive": {
                "stiffness": 3.0,
                "damping": 0.05,
                "armature": 0.0001,
                "max_effort_Nm": 10.0,
                "target_speed_rad_s": 0.5,
            },
            "solver": {"position_iterations": 64, "velocity_iterations": 4},
            "controller": "absolute_joint_positions",
            "physics_dt_s": self.sim.dt,
            "decimation": self.decimation,
            "control_dt_s": self.sim.dt * self.decimation,
            "seed": self.seed,
            "num_envs": 1,
            "table_top_z_w_m": 0.75,
            "robot_base_pos_w_m": [-0.5, 0.0, 0.75],
            "tcp_body": "base_link_0",
            "tcp_offset_m": [0.0, 0.0, 0.135],
            "quaternion_order": "xyzw",
            "action_size": 7,
            "processed_action_size": 7,
            "action_layout": ARM_JOINTS + ["gripper"],
            "gripper_commands": {"open": 1, "close": -1},
            "master_targets_rad": {"open": 0.0, "close": 0.72},
            "processed_actions": "six joint targets and one ramped gripper target in radians",
            "observation_layout": {"robot_state": [0, 7]},
            "policy_state_layout": ARM_JOINTS + ["finger_joint"],
            "pad_reference_points": {name: list(pt) for name, pt in PAD_POINTS.items()},
        }


def measurable_robot_state(env: Any) -> torch.Tensor:
    """Read the 7D proprioceptive joint state exposed to VLA policies.

    Strictly excludes object ground truth. Joint indices are resolved by name so changes
    in internal USD articulation ordering cannot permute observation columns.

    Args:
        env: Active Isaac Lab environment containing ``env.scene["robot"]``.

    Returns:
        Float tensor of shape ``(N, 7)`` in radians: the 6 ``ARM_JOINTS`` followed by
        the measured ``finger_joint`` position.
    """
    robot = env.scene["robot"]
    joint_indices = [robot.joint_names.index(name) for name in ARM_JOINTS + ["finger_joint"]]
    return robot.data.joint_pos.torch[:, joint_indices]


def tcp_pose_b(env: Any) -> torch.Tensor:
    """Compute the actual Tool Center Point (TCP) pose in the ``robot_base`` frame.

    Reads the world pose of ``base_link_0`` (gripper base), transforms it into the
    robot base frame, and applies the local ``+0.135 m`` Z-offset along the gripper's
    current orientation.

    Args:
        env: Active Isaac Lab environment with ``env.scene["robot"]`` and
            ``env.cfg.actions.arm.{body_name, body_offset}``.

    Returns:
        Float tensor of shape ``(N, 7)`` in ``robot_base`` coordinates, ordered as
        ``[x_m, y_m, z_m, qx, qy, qz, qw]`` (meters and unit ``xyzw`` quaternion).
    """
    robot = env.scene["robot"]
    body_name = env.cfg.actions.arm.body_name
    wrist_pose_w = robot.data.body_link_pose_w.torch[:, robot.body_names.index(body_name)]
    root_pose_w = robot.data.root_pose_w.torch

    # Express gripper base in robot_base frame, then rotate and add the local tool offset.
    wrist_pos_b, wrist_quat_b = subtract_frame_transforms(
        root_pose_w[:, :3], root_pose_w[:, 3:], wrist_pose_w[:, :3], wrist_pose_w[:, 3:]
    )
    local_offset = wrist_pos_b.new_tensor([env.cfg.actions.arm.body_offset.pos])
    tcp_pos_b, tcp_quat_b = combine_frame_transforms(wrist_pos_b, wrist_quat_b, local_offset)
    return torch.cat((tcp_pos_b, tcp_quat_b), dim=1)


def jaw_gap_m(env: Any) -> float:
    """Measure the Euclidean distance in meters between opposing inner finger pads.

    Args:
        env: Active Isaac Lab environment containing ``env.scene["robot"]``.

    Returns:
        Scalar distance in meters between the left and right inner finger pad centers
        in world space (for environment index ``0``).
    """
    robot = env.scene["robot"]
    world_pad_points = []
    for link_name, local_point in PAD_POINTS.items():
        link_pose_w = robot.data.body_link_pose_w.torch[:, robot.body_names.index(link_name)]
        point_w = link_pose_w[:, :3] + quat_apply(
            link_pose_w[:, 3:], link_pose_w.new_tensor([local_point])
        )
        world_pad_points.append(point_w)
    return float((world_pad_points[1] - world_pad_points[0]).norm().item())
