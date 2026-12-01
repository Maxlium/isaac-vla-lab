"""Simulation state snapshot reset/restoration, HDF5 serialization, and pose error math.

Module Flow:
    [Episode Boundary]
        ├── reset_scene_to_defaults()                   -> Reset articulations & rigid objects to default poses
        ├── restore_simulation_state()                  -> Restore saved HDF5 state snapshot without teleporting mid-rollout
        ├── record_episode_metadata_and_initial_state() -> Persist calibration, robot metadata & initial_state to HDF5
        └── verify_recorded_robot_contract()            -> Assert HDF5 robot joint order & USD SHA-256 match live asset
"""

from __future__ import annotations

import json
from typing import Any

import h5py
import torch

from ..utils.io import sha256_file
from .robot import ARM_JOINTS, ROBOTIQ_ASSET


def restore_simulation_state(
    env: Any,
    state: dict[str, dict[str, dict[str, torch.Tensor]]],
    env_ids: torch.Tensor | slice | None = None,
) -> None:
    """Restore articulation and rigid-object states once at an episode boundary.

    Simultaneously updates joint position and velocity actuator targets to match the
    restored joint state so residual PD targets from a previous rollout cannot pull the
    arm away on the first physics tick.

    Args:
        env: Active Isaac Lab environment holding ``env.scene`` and ``env.sim``.
        state: Nested dictionary keyed by ``"articulation"`` and ``"rigid_object"``, then
            by scene asset name. Each entry contains ``root_pose`` ``(N, 7)`` (world XYZ m +
            ``xyzw``) and ``root_velocity`` ``(N, 6)`` (world linear m/s + angular rad/s);
            articulations additionally include ``joint_position`` ``(N, J)`` and
            ``joint_velocity`` ``(N, J)``.
        env_ids: Environment indices to restore, or ``None`` for all environments.
    """
    for name, articulation in env.scene.articulations.items():
        art_state = state["articulation"][name]
        articulation.write_root_pose_to_sim_index(root_pose=art_state["root_pose"], env_ids=env_ids)
        articulation.write_root_velocity_to_sim_index(
            root_velocity=art_state["root_velocity"], env_ids=env_ids
        )
        articulation.write_joint_state_to_sim_index(
            position=art_state["joint_position"],
            velocity=art_state["joint_velocity"],
            env_ids=env_ids,
        )
        articulation.set_joint_position_target_index(
            target=art_state["joint_position"], env_ids=env_ids
        )
        articulation.set_joint_velocity_target_index(
            target=art_state["joint_velocity"], env_ids=env_ids
        )

    for name, rigid_obj in env.scene.rigid_objects.items():
        obj_state = state["rigid_object"][name]
        rigid_obj.write_root_pose_to_sim_index(root_pose=obj_state["root_pose"], env_ids=env_ids)
        if name != "planning_obstacle":
            rigid_obj.write_root_velocity_to_sim_index(
                root_velocity=obj_state["root_velocity"], env_ids=env_ids
            )

    # Synchronize forward kinematics and sensor buffers without advancing simulation time.
    env.sim.forward()
    env.scene.update(0.0)


def reset_scene_to_defaults(env: Any, env_ids: torch.Tensor | slice) -> None:
    """Reset all scene articulations and rigid bodies to their configured initial states.

    Args:
        env: Active Isaac Lab environment passed by the ``reset_scene`` event manager.
        env_ids: Environment indices to reset (e.g., ``tensor([0])``).
    """
    state: dict[str, dict[str, dict[str, torch.Tensor]]] = {
        "articulation": {},
        "rigid_object": {},
    }

    for name, articulation in env.scene.articulations.items():
        state["articulation"][name] = {
            "root_pose": articulation.data.default_root_pose.torch[env_ids].clone(),
            "root_velocity": articulation.data.default_root_vel.torch[env_ids].clone(),
            "joint_position": articulation.data.default_joint_pos.torch[env_ids].clone(),
            "joint_velocity": articulation.data.default_joint_vel.torch[env_ids].clone(),
        }

    for name, rigid_obj in env.scene.rigid_objects.items():
        state["rigid_object"][name] = {
            "root_pose": rigid_obj.data.default_root_pose.torch[env_ids].clone(),
            "root_velocity": rigid_obj.data.default_root_vel.torch[env_ids].clone(),
        }

    # Convert environment-local default positions into world coordinates.
    for category in state.values():
        for asset_state in category.values():
            asset_state["root_pose"][:, :3] += env.scene.env_origins[env_ids]

    restore_simulation_state(env, state, env_ids)


def write_initial_state_hdf5(group: h5py.Group, state: dict[str, Any]) -> None:
    """Recursively serialize a nested simulation state dictionary into an HDF5 group.

    Args:
        group: Open ``h5py.Group`` (typically ``file["initial_state"]``).
        state: Nested dictionary of ``torch.Tensor`` leaves returned by ``env.scene.get_state``.
    """
    for key, value in state.items():
        if isinstance(value, dict):
            write_initial_state_hdf5(group.create_group(key), value)
        else:
            group.create_dataset(key, data=value.cpu().numpy())


def read_initial_state_hdf5(group: h5py.Group, device: str | torch.device) -> dict[str, Any]:
    """Recursively load an HDF5 ``initial_state`` group back into device tensors.

    Args:
        group: Open ``h5py.Group`` written by :func:`write_initial_state_hdf5`.
        device: Target PyTorch device (e.g., ``"cpu"`` or ``env.device``).

    Returns:
        Nested dictionary ready for :func:`restore_simulation_state`.
    """
    return {
        key: (
            read_initial_state_hdf5(item, device)
            if isinstance(item, h5py.Group)
            else torch.tensor(item[:], device=device)
        )
        for key, item in group.items()
    }


def record_episode_metadata_and_initial_state(
    recorder: Any,
    env: Any,
    settings: dict[str, Any],
) -> None:
    """Write episode-level configuration, camera intrinsics/extrinsics, and initial state to HDF5.

    Args:
        recorder: Active ``EpisodeRecorder`` instance. No-op when ``recorder.file`` is ``None``
            (summary-only verification mode).
        env: Settled single-environment Isaac Lab instance at step ``0``.
        settings: Resolved scene configuration dictionary for the current episode.
    """
    if not recorder.file:
        return

    front_cam = env.scene["front_camera"]
    wrist_cam = env.scene["wrist_camera"]

    recorder.file.attrs["task_settings"] = json.dumps(settings)
    recorder.file.attrs["robot_metadata"] = json.dumps(env.cfg.get_ep_meta())
    recorder.file.attrs["camera_intrinsics"] = (
        front_cam.data.intrinsic_matrices.torch[0].cpu().numpy()
    )
    recorder.file.attrs["camera_position_w"] = front_cam.data.pos_w.torch[0].cpu().numpy()
    recorder.file.attrs["camera_quaternion_ros_xyzw"] = (
        front_cam.data.quat_w_ros.torch[0].cpu().numpy()
    )
    recorder.file.attrs["wrist_camera_intrinsics"] = (
        wrist_cam.data.intrinsic_matrices.torch[0].cpu().numpy()
    )
    recorder.file.attrs["wrist_camera_mount"] = json.dumps(settings["wrist_camera"])

    write_initial_state_hdf5(
        recorder.file.create_group("initial_state"),
        env.scene.get_state(is_relative=True),
    )


def verify_recorded_robot_contract(hdf5_file: h5py.File) -> None:
    """Assert that a recorded HDF5 file's robot joint layout and USD asset match the codebase.

    Args:
        hdf5_file: Open native demonstration ``h5py.File`` containing ``attrs["robot_metadata"]``.

    Raises:
        ValueError: If ``arm_joint_names`` or ``asset_wrapper_sha256`` differs from the live asset.
    """
    saved_meta = json.loads(hdf5_file.attrs["robot_metadata"])
    if (
        saved_meta.get("arm_joint_names") != ARM_JOINTS
        or saved_meta.get("asset_wrapper_sha256") != sha256_file(ROBOTIQ_ASSET)
    ):
        raise ValueError(
            "Recorded robot joint order or USD wrapper SHA-256 differs from the active robot asset."
        )


def quaternion_geodesic_angle(quat_a: torch.Tensor, quat_b: torch.Tensor) -> torch.Tensor:
    """Compute the geodesic rotation angle in radians between unit quaternions.

    Handles the double-cover antipodal equivalence ``q == -q`` accurately via ``atan2``
    and works identically for ``xyzw`` or ``wxyz`` provided both inputs share the same order.

    Args:
        quat_a: Unit quaternion tensor of shape ``(..., 4)``.
        quat_b: Unit quaternion tensor of shape ``(..., 4)`` in the same component order.

    Returns:
        Non-negative angle tensor of shape ``(...)`` in radians within ``[0, pi]``.
    """
    diff_norm = (quat_a - quat_b).norm(dim=-1)
    sum_norm = (quat_a + quat_b).norm(dim=-1)
    return 4.0 * torch.atan2(
        torch.minimum(diff_norm, sum_norm), torch.maximum(diff_norm, sum_norm)
    )
