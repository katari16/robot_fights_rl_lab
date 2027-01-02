# G1 controller evaluation

For head to head matches, submit a skill planner in the [G1 policy arena](g1_policy_arena.md).

Can a controller finish a kick when the robot gets pushed? Upload one ONNX file and request the same motion from two simulated Unitree G1s. The left robot runs without a push. The right robot receives a timed force on its torso. Each robot has its own observations, action history and recurrent state.

![Evaluation of a GigaBrain kick with and without a 120 N push](assets/g1-controller-evaluation.png)

## Run the evaluator

Use Linux with Python 3.11 or 3.12, uv and `libseccomp.so.2` (Ubuntu package `libseccomp2`). The default backend needs a CUDA GPU. Run from the repository root. The first mjswan build downloads Node dependencies.

```bash
uv sync --project fighter --extra mjlab --locked
uv sync --project simulation --locked
uv run --project fighter --extra mjlab --locked python -m fighter.download
uv run --project fighter --extra mjlab --locked python -m fighter.gloves
uv run --project fighter --extra mjlab --locked python -m fighter.cad
uv run --project fighter --extra mjlab --locked python -m fighter.eval_server --no-browser
```

Open [the evaluator](http://127.0.0.1:18770/). For a remote GPU, run `ssh -N -L 18770:127.0.0.1:18770 USER@GPU_HOST` on your laptop. Leave the tunnel running. For CPU MuJoCo, omit `--extra mjlab` throughout and add `--backend mujoco` to the last command.

1. Enter a username. Select **GigaBrain** for the released controller or **Student** for the small example. Both follow the same upload and validation path as your file.
2. Select **Right kick**, **120 N**, **Robot right** and **Extension**. Choose three repetitions and click **Run evaluation**.
3. Pick a trial, drag the timeline or click the tilt chart. The purple band marks the push. Check the lowest pelvis height and any failed checks. Download JSON for the complete trajectories.
4. To change one condition, open a saved run and select **Load this controller into the form**. A new upload lets you change the username.

**Full suite** tests stand, guard, left punch, right punch and right kick. Each gets an 80 N push toward the robot’s right and another backward in separate trials. The ten clean comparisons include two runs of each skill.

## Submit your own controller

The evaluator chooses the skill and supplies its reference motion. Your model predicts 29 normalized joint commands every 20 ms. A high level skill selector or the GigaBrain decoder alone requires a different interface.

Use the [rsl-g1-v1 contract](../fighter/checkpoints/eval/contract.json) for exact joint order, scaling and field offsets. The single ONNX input `obs` has shape `[1, 537]` and output `action` has shape `[1, 29]`. Both use float32. Slices below exclude the upper bound.

| Slice | Values |
| --- | --- |
| 0 to 93 | Body angular velocity, joint angles relative to nominal, joint velocities, previous action and body gravity direction |
| 93 to 97 | Motion mode, fixed at [1, 0, 0, 0] |
| 97 to 387 | Ten reference joint poses in policy order |
| 387 to 447 | First two columns of each relative rotation matrix, flattened by row |
| 447 to 477 | Reference displacements in the previous reference frame |
| 477 to 507 | Aligned reference positions relative to the measured robot base, in body coordinates |
| 507 to 537 | Gravity direction for each reference pose |

The window starts at the current reference frame and repeats the last frame at the end. The controller receives motion relative to the starting position and heading. This uses simulated base pose estimation. The checkpoint receives no push schedule or opponent state. See the [observation builder](../fighter/trackers.py) and [reference transform](../external/giga-brain-wbc/evaluation/run.py).

The simulator computes `joint_target_rad = zero_angles_rad + scale_rad * action` in policy order, then maps the targets to the motors. Optional `state_NAME` inputs need matching `next_NAME` outputs with identical fixed float32 shapes. Memory starts at zero for every trial and robot. Up to eight pairs and 524,288 state values are supported.

Use one self-contained file up to 64 MiB with fixed dimensions and standard deterministic ONNX operations. The worker rejects external weights, custom operations, control flow, nonfinite outputs and action magnitudes above 100. That last bound catches numerical errors. Motor limits are enforced separately.

## What counts as a pass

The [mode 15 boxing model](g1_physics.md) runs at 200 Hz, with WBC-AGILE motor delay fixed at 10 ms for legs and waist and zero for arms. The G1s start 1.65 m apart. They keep floor, self and ring contacts. Direct contact between the robots is disabled to isolate the disturbance. Use the [contact demo](fighter.md) to test strikes against an opponent.

The force lasts 40 physics steps, or 0.20 s, in a direction fixed to the starting heading. Select 0 to 250 N. Entry starts at 0.90 s, extension at 1.60 s and return at 2.30 s. Kick extension and return start 0.40 s later. These are scheduled times for comparison across models.

Each lane must meet all of the following [checks](../fighter/skill_eval.py).

* Pelvis height stays above 0.55 m and the vertical component of its up axis stays above 0.70. Final tilt is below 0.35 rad.
* Joint tracking RMSE stays below 0.40 rad over the full trial. Peak sampled joint speed stays within the model limit. Fewer than 5% of joint and physics step samples reach 95% of the effort limit.
* The requested pose is reached at least once after the first 0.5 s of the motion. Guard needs both wrists above 0.90 m. A punch needs the correct wrist over 0.34 m forward, within 0.24 m laterally and between 0.80 and 1.15 m high. A kick needs the right ankle over 0.35 m forward and above 0.35 m. Stand has no additional reach check.

Recovery time measures the start of the first half second below 12° tilt and above 0.68 m after release. A recovery can follow a failed balance check. The replay contains the reset pose and every 50 Hz pose thereafter. The force begins at `start_frame` and ends before `end_frame`.

## Measured results

These are [local GPU measurements](results/fighter/controller-eval.json) from mjlab. The file keeps hashes and metrics and omits the per-frame arrays.

| Controller | Clean passes | 80 N passes |
| --- | ---: | ---: |
| GigaBrain WBC 0.5 | 10/10 | 10/10 |
| [Example student](../fighter/checkpoints/eval/student.onnx) | 4/10 | 0/10 |

The student learned from 9,888 simulated GigaBrain observation and action pairs. It passed stand and guard without a push. The training error was only 0.043 in action units, yet the student lost balance once its own actions changed the next observation.

At 120 N to the right during a kick, one GigaBrain run dipped to 0.5496 m and recovered. Another passed. In a separate batch, all ten repeats passed with minimum heights between 0.568 and 0.606 m. Small differences in contact simulation can affect a borderline result. The UI flags differences above 0.02 rad between the two robots before the push. Two student trials crossed that threshold. Avoid attributing those differences entirely to the push.

These tests measure tracking and balance in simulation. They do not establish hardware safety, striking power or match performance.

## Reproduce the checks

After setup, use the fighter environment from the repository root.

```bash
fighter/.venv/bin/python -m fighter.trackers fighter/output/gigabrain.onnx
fighter/.venv/bin/python -m fighter.skill_eval fighter/output/gigabrain.onnx --skill right_kick --force 120 --direction right --repeats 10 --output fighter/output/kicks.json
fighter/.venv/bin/python -m fighter.skill_eval fighter/checkpoints/eval/student.onnx --skill suite --output fighter/output/student.json
fighter/.venv/bin/python -m fighter.train_example_tracker --output fighter/output/retrained.onnx
RUN_MJLAB_TESTS=1 fighter/.venv/bin/python -m unittest fighter.tests.test_skill_eval
```

The [browser test](../fighter/tests/check_eval_browser.py) needs Playwright, Chromium and the default server running. From a separate environment with Playwright installed, run `python fighter/tests/check_eval_browser.py`. It submits test files under `rsl-check` and saves screenshots in `fighter/output/eval-browser/`.

## Hosting and provenance

The server binds to loopback. Usernames are labels, and anyone with access to this instance can inspect results and rerun saved controllers. Uploads and completed runs persist under `fighter/output/eval/private/`. Only the viewer and example downloads live under `public/`. The server validates and runs ONNX inside a separate Linux process with system call, memory and time limits. Keep this instance private. Public submissions would need authentication, storage quotas, stronger workload isolation and a retention policy.

The [released GigaBrain weights](https://huggingface.co/open-gigaai/GigaBrain-WBC-0.5) are verified and combined locally. The [student trainer](../fighter/train_example_tracker.py) fits a small feedforward network. The interface borrows the idea of a fixed submission format from [HoloBoxing](https://github.com/HorizonRobotics/HoloMotion/blob/master/holoboxing/README.md) and timed disturbances from [push-mimic](https://github.com/DollhouseRobotics/push-mimic/blob/main/src/push_mimic/tasks/tracking/rl/push_eval.py). The observation layout and pass criteria here belong to this repository.
