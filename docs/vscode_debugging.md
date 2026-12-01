# Step-by-Step Debugging in VS Code

Open the repository root in VS Code with the **Python Debugger** extension enabled. All debug configurations live in [.vscode/launch.json](../.vscode/launch.json) and write temporary outputs to `outputs/debug/<debugRun>/` (default: `walkthrough`).

- **F5**: Start / Continue to next breakpoint
- **F10**: Step Over (execute current line and stay in current function)
- **F11**: Step Into (enter called function)

> [!NOTE]
> Configurations **02a**, **02b**, and **05** launch Isaac Sim (`$ISAAC_PYTHON`). When prompted for `omniKitEula`, type uppercase `YES` only after reading and accepting the [NVIDIA Omniverse License Agreement](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html) (or press `Esc` to cancel). Delete `outputs/debug/walkthrough/` once you finish stepping through the pipeline.

---

## 01 Manifest (`01 Manifest | Generate 1 Train + 1 Val + 1 Test (red_right)`)

1. Set a breakpoint in [layouts.py](../src/isaac_vla_lab/tasks/color_tray_sorting/layouts.py) inside `build_stratified_red_grid_manifest()` where `resolve_sorting_layout(...)` is called.
2. Press **F5** and inspect `red_xy` (world meters). Step into `resolve_sorting_layout()` (**F11**) to see how green and blue cubes retain nominal slot coordinates while footprint clearances are checked.
3. Disable the inner loop breakpoint and continue (**F5**) to the split round-robin loop to watch `test`, `validation`, and `train` each claim one disjoint spatial region point.

---

## 02a Collect Scripted Demos (`02a Collect (Scripted) | 2 Episodes via Script + cuRobo`)

1. Set a breakpoint in [batch_runner.py](../src/isaac_vla_lab/collectors/batch_runner.py) at `proc = subprocess.run(command, ...)` inside `_collect_single_case_worker()` to inspect `case_id`, `layout_payload`, and the isolated `ISAAC_PYTHON` command (`subProcess: true` automatically attaches to the child worker).
2. Set a breakpoint in [scripted_expert.py](../src/isaac_vla_lab/tasks/color_tray_sorting/scripted_expert.py) at `plan_and_execute_joint_trajectory(executor, pre_grasp_pose_b, "planned_approach", report)` inside `execute_sorting_scripted_episode()`. Compare `grasp_xyz_b` and `pre_grasp_pose_b` in `robot_base` coordinates, then step into cuRobo trajectory planning (**F11**) if desired.
3. Set a conditional breakpoint (`self.count == 0`) in [recorder.py](../src/isaac_vla_lab/envs/recorder.py) inside `EpisodeRecorder.after()` to inspect the 7D `action` (`6 arm joints + +-1 gripper`), 8D `tcp_reference`, and how `T` actions pair with `T + 1` observations. Disable per-step breakpoints and press **F5** to finish both episodes.

---

## 02b Replay (`02b Replay | Verify Recorded Native HDF5 Episode`)

Set a breakpoint in [replay.py](../src/isaac_vla_lab/collectors/replay.py) at `restore_simulation_state(...)` inside `replay_recorded_episode()` to watch how a saved HDF5 snapshot is restored and re-actuated step-by-step without calling cuRobo or the scripted expert.

---

## 03 Convert (`03 Convert | Native HDF5 -> LeRobot v3 Dataset`)

1. Set a breakpoint in [lerobot_converter.py](../src/isaac_vla_lab/datasets/lerobot_converter.py) inside `audit_native_hdf5_episodes()` right after `actions = file["actions"][:]` and `states = file["observations/robot_state"][:]`. Step over (**F10**) and compare `actions.shape` (`(T, 7)`) vs. `states.shape` (`(T + 1, 7)`).
2. Add a conditional breakpoint (`t == 0`) at `dataset.add_frame(frame)` inside `write_lerobot_split()` to inspect `frame.keys()`, `frame["task"]`, and the `(480, 640, 3)` dual-camera arrays before H.264 encoding.

---

## 04 Train (`04a` -> `04b` -> `04c`)

- **04a Prepare Workspace**: Break in [smolvla_train.py](../src/isaac_vla_lab/policies/smolvla_train.py) at `fraction = compute_holdout_fraction(...)` inside `prepare_training_workspace()` to see how normalization stats are computed solely from `train` and how `eval_split` (`0.25` for 1 train + 1 val) is solved.
- **04b Inspect Command**: Break at the `return cmd + [...]` line of `build_accelerate_train_command()` to inspect all Accelerate and `lerobot_train` flags.
- **04c Single Optimizer Step**: Break in `third_party/lerobot/src/lerobot/scripts/lerobot_train.py` at `batch = next(dl_iter)` and `loss, output_dict = policy.forward(batch)` (`justMyCode: false`) to inspect normalized batch tensors (`observation.state`, `action` chunk `[1, 50, 7]`) and a single BF16 backward/optimizer step.

---

## 05 Closed-Loop Policy Evaluation (`05 Eval | Closed-Loop SmolVLA Rollout on 1 Frozen Test Case`)

Evaluates the retained `smolvla_120ep_20k_steps` best SmolVLA checkpoint on frozen test layout `test-red-001-red-right` across two processes (`evaluator.py` on GPU 1 and `sim_rollout_worker.py` on GPU 0):

1. Set a conditional breakpoint (`req_step == 0`) in [sim_rollout_worker.py](../src/isaac_vla_lab/policies/sim_rollout_worker.py) at `resp = _rpc_exchange(...)` inside `run_single_rollout_case()`. Inspect `obs.keys()` (strictly `state`, `front`, `wrist`, `instruction`—zero object ground truth).
2. Set a breakpoint in [evaluator.py](../src/isaac_vla_lab/policies/evaluator.py) inside `predict_action_chunk()` at `actions = full_chunk[0, :execute_steps]...` to inspect the `[1, 50, 7]` predicted chunk and the `[5, 7]` slice returned over IPC.
3. Set a conditional breakpoint (`recorder.count == 0`) back in `run_single_rollout_case()` at `env.step(...)` to compare `raw_act` vs. `native_act` (thresholding `raw_act[6]` at `0.0` to `±1.0`), step over physics, and inspect `metrics` and `RealtimeSideBySideVideo`.
