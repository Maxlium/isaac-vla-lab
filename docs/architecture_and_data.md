# Architecture, Data Contract & Extending to New Tasks

## 1. End-to-End Pipeline Overview

```text
configs/env/<scene>.json + configs/tasks/<task>.json
    │
    ▼  (1) scripts/01_make_manifest.sh -> datasets/manifest.py
layouts.json  [Disjoint train / validation / frozen test initial states]
    │
    ├──► (2A) scripts/02a_collect_script.sh   -> collectors/scripted.py   (Clean ManagerBasedEnv + cuRobo + DLS)
    ├──► (2B) scripts/02c_collect_mimic.sh    -> collectors/mimic.py      (SortingMimicEnv + Waypoint Interpolation)
    └──► (2C) scripts/02d_collect_skillgen.sh -> collectors/skillgen.py   (SortingMimicEnv + SkillGen + cuRobo)
            │
            ▼
        raw/*.hdf5  [T actions, T+1 observations, initial_state & ground-truth auxiliary/*]
            │
            ▼  (3) scripts/03_convert_lerobot.sh -> datasets/lerobot_converter.py
        lerobot/{train,validation}  [10 fps H.264 RGB + 7D state o[t] paired with 7D action a[t]]
            │
            ▼  (4) scripts/04_train_smolvla.sh -> policies/smolvla_train.py
        SmolVLA Checkpoint  [Train-only stats normalization, BF16 Accelerate fine-tuning]
            │
            ▼  (5) scripts/05_eval_policy.sh -> policies/{evaluator.py, sim_rollout_worker.py}
        Closed-Loop Rollout Report & 10 fps Side-by-Side MP4 Videos
```

---

## 2. Coordinate Frames, Timing & Data Contract

### Coordinate & Quaternion Conventions
- **World Frame (`_w`)**: Tabletop top surface lies at `z = 0.75 m`. The UR5e base is mounted at `(-0.5, 0.0, 0.75) m` facing `+X` (**robot left = `+Y`**, **robot right = `-Y`**). Scene object and receptacle positions in `configs/env/*.json` and `layouts.json` are specified in world meters.
- **Robot Base Frame (`_b`)**: Centered at the UR5e base link. TCP poses (`tcp_pose_b`), local DLS IK targets, and cuRobo obstacle boxes are expressed in `robot_base` meters.
- **Quaternions**: Project modules store unit quaternions as **`xyzw`** (`[qx, qy, qz, qw]`). Conversions to cuRobo's internal `wxyz` convention are strictly isolated inside `planning/curobo_planner.py` and `collectors/skillgen.py`.

### Control Clock & Observation/Action Schema
- **Timing**: Physics steps at `100 Hz` (`sim.dt = 0.01 s`) with `decimation = 10` (`control_dt_s = 0.1 s`, **10 Hz** control and camera capture).
- **Native HDF5 vs. LeRobot Pairing**: Each native HDF5 stores **`T` actions** and **`T + 1` observations** (`o[0] .. o[T]`). `03_convert_lerobot.sh` (`scripts/cli/convert_lerobot.py`) pairs pre-action observation `o[t]` with expert action `a[t]` for `t = 0 .. T-1` and leaves terminal `o[T]` and `auxiliary/*` in the native HDF5 for replay and physical auditing.

| Field | Shape & Type | Description | Exposed to Policy? |
| --- | --- | --- | :---: |
| `observations/robot_state` (`observation.state`) | `float32 (7,)` | Measured joint angles (rad): 6 `ARM_JOINTS` + `finger_joint` | Yes |
| `observations/rgb_front` (`observation.images.front`) | `uint8 (480, 640, 3)` | Fixed front-view RGB camera (`front_v1`) | Yes |
| `observations/rgb_wrist` (`observation.images.wrist`) | `uint8 (480, 640, 3)` | Articulated outer-wrist RGB camera (`wrist_outer_v1`, ROS offset) | Yes |
| `language` (`task`) | `str` | Natural-language instruction (e.g., `"Put the red cube into the right tray."`) | Yes |
| `actions` (`action`) | `float32 (7,)` | 6 absolute arm joint targets (rad) + binary gripper (`+1` open, `-1` close) | Target |
| `initial_state/*`, `auxiliary/*` | HDF5 groups | Full PhysX snapshot, ground-truth object poses/velocities & TCP poses | **No** (Expert/Eval only) |

---

## 3. Comparing the Three Collection Methods

All three collectors share the exact same `SafetyMonitor` (`collectors/base.py`), `EpisodeRecorder` (`envs/recorder.py`), and 10-step continuous physical placement verification, while differing cleanly in how actions are synthesized:

| Collector | Shell Script | CLI & Library Module | Motion Synthesis Mechanism | Requires Seed HDF5? |
| --- | --- | --- | --- | :---: |
| **Scripted** | `scripts/02a_collect_script.sh` | `scripts/cli/collect_script.py` -> `collectors/scripted.py` | Explicit state machine on standard `SortingEnv`: cuRobo collision-free global plans + local DLS straight-line grasp/place | No |
| **Mimic** | `scripts/02c_collect_mimic.sh` | `scripts/cli/collect_mimic.py` -> `collectors/mimic.py` | Official Isaac Lab `DataGenerator` on `SortingMimicEnv`: SE(3) object-centric subtask warping + linear waypoint interpolation | Yes (`02b_annotate_seeds.sh`) |
| **SkillGen** | `scripts/02d_collect_skillgen.sh` | `scripts/cli/collect_skillgen.py` -> `collectors/skillgen.py` | Official Isaac Lab `DataGenerator` + `SkillGenCuroboPlanner`: replays contact-rich skills from seeds and plans collision-free cuRobo transitions (with carried-object sphere) between skills | Yes (`02b_annotate_seeds.sh`) |

---

## 4. Task Variants: `red_right` vs. `sorting_6tasks`

Both variants run on the same `color_tray_sorting` scene (`configs/env/color_tray_sorting.json`) and emit a unified `layouts.json` schema (`cube_xy_m` per layout group):

- **`configs/tasks/red_right.json` (`--task red_right`)**: Single instruction (`"Put the red cube into the right tray."`). Green and blue cubes remain at fixed nominal slots while the red cube is sampled over a `15 × 15` grid partitioned into `3 × 3` spatial regions interleaved across `train`, `validation`, and `test`.
- **`configs/tasks/sorting_6tasks.json` (`--task sorting_6tasks`)**: Expands all 6 instructions (`{red, green, blue} × {left, right}`) across `3! = 6` slot color permutations with continuous `±5 cm` XY jitter and a `5 cm` minimum 6D Euclidean separation across all splits.

---

## 5. How to Add a New Scene & Task

The core infrastructure (`utils/`, `envs/`, `planning/`, `collectors/`, `datasets/`, `policies/`, and `scripts/`) is **100% task-agnostic**. Scene-specific logic is isolated behind the `BaseTask` plugin interface (`src/isaac_vla_lab/tasks/base.py`).

To add a new tabletop manipulation task (for example, `block_stacking` or `mug_in_bin`):

1. **Add Scene & Task Configs**:
   - Create `configs/env/<your_scene>.json` setting `"task": "<your_task_id>"`, `control_dt_s`, `front_camera`, `wrist_camera`, `"cases"` (instruction map), and task geometry.
   - Create `configs/tasks/<your_variant>.json` defining `default_splits`, `default_seed`, and `instructions`.
2. **Implement `BaseTask` under `src/isaac_vla_lab/tasks/<your_task_pkg>/`**:
   - Reuse `TabletopRobotSceneCfg` (`envs/robot.py`) and `attach_dual_cameras` (`envs/cameras.py`) to keep the UR5e + Robotiq 7D action/state and dual-camera contract identical.
   - Implement the methods on `BaseTask`:
     - `parse_instruction()`, `build_manifest()`, and `resolve_episode_settings()`
     - `make_env_cfg()`, `configure_episode()`, `apply_frozen_layout()`, and `snapshot_settled_objects()`
     - `collect_auxiliary_observations()` and `evaluate_step_safety_and_success()`
     - `build_planning_obstacles()` and `run_scripted_expert()` (plus `make_mimic_env_cfg` / `build_seed_episode_payload` if using Mimic/SkillGen)
3. **Register Your Task**:
   - Decorate your `BaseTask` subclass with `@register_task("<your_task_id>")` and import it in `src/isaac_vla_lab/tasks/__init__.py`.
4. **Run Existing Scripts Unchanged**:
   - Set `SCENE_CONFIG=configs/env/<your_scene>.json` and `TASK=configs/tasks/<your_variant>.json` (or pass `--scene` / `--task`) when invoking `01_make_manifest.sh`, `02a_collect_script.sh`, and `05_eval_policy.sh`. `03_convert_lerobot.sh` and `04_train_smolvla.sh` automatically discover your task from recorded HDF5 `task_settings`!
