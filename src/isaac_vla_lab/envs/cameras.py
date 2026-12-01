"""Dual-camera (front + wrist) configuration, calibration verification, and RGB capture.

Module Flow:
    [Scene Config: front_camera & wrist_camera]
        ├── attach_dual_cameras()           -> Add pinhole FrontCamera & wrist-mounted WristCamera
        ├── calibrate_and_warm_cameras()    -> Set world pose, reset buffers & render 8 warm-up frames
        ├── set_viewport_camera()           -> Switch interactive GUI viewport ('front' or 'wrist')
        ├── capture_camera_rgb()            -> Extract [480, 640, 3] uint8 RGB + hardware frame counter
        └── verify_wrist_camera_mount()     -> Assert live wrist pose matches parent * offset (<0.1mm)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from isaaclab.utils.math import combine_frame_transforms

from .state import quaternion_geodesic_angle


def attach_dual_cameras(scene_cfg: Any, settings: dict[str, Any]) -> None:
    """Attach the fixed ``front_camera`` and articulated ``wrist_camera`` to a scene config.

    Preserves the exact mounting hierarchy, intrinsics, and ROS camera convention required
    by the VLA visual observation contract across all tasks.

    Args:
        scene_cfg: Isaac Lab ``InteractiveSceneCfg`` instance to mutate (e.g., ``cfg.scene``).
        settings: Scene dictionary containing ``front_camera`` (``width``, ``height``,
            ``focal_length_mm``, ``horizontal_aperture_mm``) and ``wrist_camera``
            (``parent_prim``, ``offset_pos_m``, ``offset_quat_ros_xyzw``, intrinsics).
    """
    front_spec = settings["front_camera"]
    scene_cfg.front_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/FrontCamera",
        update_period=0.0,
        width=front_spec["width"],
        height=front_spec["height"],
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=front_spec["focal_length_mm"],
            horizontal_aperture=front_spec["horizontal_aperture_mm"],
            clipping_range=(0.05, 10.0),
        ),
    )

    wrist_spec = settings["wrist_camera"]
    scene_cfg.wrist_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/" + wrist_spec["parent_prim"] + "/WristCamera",
        update_period=0.0,
        width=front_spec["width"],
        height=front_spec["height"],
        data_types=["rgb"],
        update_latest_camera_pose=True,
        offset=CameraCfg.OffsetCfg(
            pos=tuple(wrist_spec["offset_pos_m"]),
            rot=tuple(wrist_spec["offset_quat_ros_xyzw"]),
            convention="ros",
        ),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=wrist_spec["focal_length_mm"],
            horizontal_aperture=wrist_spec["horizontal_aperture_mm"],
            clipping_range=(0.01, 10.0),
        ),
    )


def calibrate_and_warm_cameras(env: Any, settings: dict[str, Any]) -> Any:
    """Apply the fixed front-camera extrinsics, reset both sensors, and warm up rendering.

    Renders 8 frames without calling ``env.step()`` so RTX sensor buffers settle on the
    initial scene state without advancing physics time or robot actuation.

    Args:
        env: Instantiated Isaac Lab environment containing ``front_camera`` and ``wrist_camera``.
        settings: Scene dictionary providing ``front_camera.eye_w_m`` and ``front_camera.lookat_w_m``
            in world coordinates (3-element lists in meters).

    Returns:
        The calibrated ``front_camera`` sensor instance.
    """
    front_spec = settings["front_camera"]
    front_cam = env.scene["front_camera"]
    front_cam.set_world_poses_from_view(
        torch.tensor([front_spec["eye_w_m"]], device=env.device),
        torch.tensor([front_spec["lookat_w_m"]], device=env.device),
    )
    front_cam.reset()
    env.scene["wrist_camera"].reset()

    for _ in range(8):
        env.sim.render()
    return front_cam


def set_viewport_camera(env: Any, settings: dict[str, Any], view: str) -> None:
    """Switch the interactive Omniverse GUI viewport camera when running with ``HEADLESS=0``.

    Args:
        env: Active Isaac Lab environment (no-op when ``env.sim.has_gui`` is ``False``).
        settings: Scene dictionary containing ``wrist_camera.parent_prim``.
        view: Desired viewport perspective: ``"wrist"`` for wrist camera, or ``"front"``
            (and any other non-``"wrist"`` value) for the fixed front camera.

    Raises:
        RuntimeError: If GUI mode is enabled but no active Omniverse viewport is available.
    """
    if not env.sim.has_gui:
        return

    from omni.kit.viewport.utility import get_active_viewport

    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("GUI mode is active, but no Omniverse viewport was found.")

    camera_prim = (
        f"/World/envs/env_0/{settings['wrist_camera']['parent_prim']}/WristCamera"
        if view == "wrist"
        else "/World/envs/env_0/FrontCamera"
    )
    viewport.set_active_camera(camera_prim)


def capture_camera_rgb(env: Any, sensor_name: str = "front_camera") -> tuple[np.ndarray, int]:
    """Read a single synchronized RGB image and hardware frame index from a camera sensor.

    Args:
        env: Active Isaac Lab environment with rendered camera outputs.
        sensor_name: Key in ``env.scene``, either ``"front_camera"`` or ``"wrist_camera"``.

    Returns:
        Tuple ``(rgb_image, frame_number)`` where ``rgb_image`` is a contiguous CPU
        ``np.ndarray`` of shape ``(480, 640, 3)`` and dtype ``uint8``, and ``frame_number``
        is the integer capture counter used to detect dropped or duplicated frames.

    Raises:
        RuntimeError: If the image shape/dtype differs from ``(480, 640, 3) uint8`` or if
            the image is blank/unrendered (standard deviation ``< 5.0``).
    """
    camera = env.scene[sensor_name]
    image = camera.data.output["rgb"].torch[0, ..., :3].cpu().numpy().copy()
    if image.dtype != np.uint8 or image.shape != (480, 640, 3) or float(image.std()) < 5.0:
        raise RuntimeError(
            f"Camera '{sensor_name}' returned an invalid or blank RGB frame "
            f"(shape={image.shape}, dtype={image.dtype}, std={float(image.std()):.2f})."
        )
    frame_number = int(camera.frame.torch[0].item())
    return image, frame_number


def verify_wrist_camera_mount(env: Any, settings: dict[str, Any]) -> tuple[float, float]:
    """Verify that the live wrist camera pose tracks its parent gripper body transform.

    Args:
        env: Active Isaac Lab environment containing ``robot`` and ``wrist_camera``.
        settings: Scene dictionary specifying ``wrist_camera.{parent_body, offset_pos_m, offset_quat_ros_xyzw}``.

    Returns:
        Tuple ``(pos_error_m, rot_error_rad)`` comparing expected vs. measured world pose.

    Raises:
        RuntimeError: If position error exceeds ``0.1 mm`` (``1e-4 m``) or rotation error
            exceeds ``0.001 rad``.
    """
    wrist_spec = settings["wrist_camera"]
    robot = env.scene["robot"]
    parent_pose_w = robot.data.body_link_pose_w.torch[
        :, robot.body_names.index(wrist_spec["parent_body"])
    ]
    expected_pos_w, expected_quat_w = combine_frame_transforms(
        parent_pose_w[:, :3],
        parent_pose_w[:, 3:],
        parent_pose_w.new_tensor([wrist_spec["offset_pos_m"]]),
        parent_pose_w.new_tensor([wrist_spec["offset_quat_ros_xyzw"]]),
    )

    wrist_cam = env.scene["wrist_camera"]
    pos_error_m = float((expected_pos_w - wrist_cam.data.pos_w.torch).norm().item())
    rot_error_rad = float(
        quaternion_geodesic_angle(expected_quat_w, wrist_cam.data.quat_w_ros.torch).item()
    )
    if pos_error_m > 1e-4 or rot_error_rad > 1e-3:
        raise RuntimeError(
            "Wrist camera deviated from its specified parent mount transform "
            f"(pos_error={pos_error_m:.6f} m, rot_error={rot_error_rad:.6f} rad)."
        )
    return pos_error_m, rot_error_rad
