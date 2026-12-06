# PICO teleoperation

This guide prepares PICO whole-body teleoperation and runs it with the G1
controller in MuJoCo. For PICO teleoperation on a real G1, follow the PICO
section in [Real G1](real_g1.md). Complete [Sim2sim deployment](sim2sim.md)
first so the deployment environment, native controller, policy, and motion
files are ready.

The PICO capture and robot retargeting steps are combined in
`deploy/teleop/pico/teleop_manager.py`. The `--robot` argument selects the
robot-specific adapter; this guide uses `g1`. Maker L01 has its own PICO
pipeline, described in [Maker L01 deployment](maker_l01.md).

PICO deployment requires the planner model, even if you plan to use pose
tracking after startup. Download `planner.onnx` by following the optional
planner step in [Sim2sim deployment](sim2sim.md#2-prepare-a-policy-motion-files-and-the-optional-planner),
and make sure it is available at
`deploy/unitree_g1/models/planner.onnx` on the machine running the G1
controller. Without this file, `deploy.sh` starts without a planner and its
`zmq_manager` input exits instead of accepting PICO commands.

## 1. Install the PICO bridge

Run this once on the machine that receives the PICO frames. The installer
creates its own `.venv-pico` Python environment, so it does not require the
MuJoCo `.venv-deploy` environment. For the MuJoCo example, the machine running
the simulator and controller still needs the deployment environment from
[Sim2sim deployment](sim2sim.md).

```bash
cd /path/to/giga-brain-wbc
bash deploy/teleop/pico/install.sh
```

The installer installs the PICO/retargeting Python dependencies, the
XRoboToolkit PC service and its Python binding, then writes
`local/pico-env.sh`. Source it in every PICO terminal:

```bash
source local/pico-env.sh
```

The controller terminal still needs `local/deploy-env.sh`; `local/pico-env.sh`
sources it automatically when it exists.

## 2. Configure the headset and trackers

You need a PICO 4 or PICO 4 Pro, two controllers, and two ankle motion
trackers. Put the PICO host and headset on the same Wi-Fi network.

1. Enable Developer Mode on the headset. Install the
   [XRoboToolkit PICO APK](https://github.com/XR-Robotics/XRoboToolkit-Unity-Client/releases/download/v1.1.1/XRoboToolkit-PICO-1.1.1.apk),
   then open it from the **Unknown** apps section.
2. Strap one tracker to each ankle with its indicator facing up. Unpair old
   trackers, hold each tracker's top button for about six seconds, and pair
   both trackers again.
3. Run the headset calibration pose while facing forward.
4. In XRoboToolkit, enter the PICO host's IPv4 address and wait for
   **WORKING**. Enable **Head** and **Controller**, choose **Send**, and select
   **Pico Motion Tracker → Full body**.

## 3. Run the three processes

The combined PICO process replaces the separate raw publisher and G1 adapter,
so only three terminals are needed. Run all commands from the repository root.

### Terminal 1: PICO capture and G1 retargeting

```bash
cd /path/to/giga-brain-wbc
source local/pico-env.sh
python deploy/teleop/pico/teleop_manager.py \
    --robot g1 --port 5556 --human-height 1.75
```

The manager reads raw PICO frames, runs G1 retargeting, and publishes pose,
planner, and controller messages on port `5556`. Set `--human-height` to the
operator's height. For Maker L01 teleoperation, follow
[Maker L01 deployment](maker_l01.md) instead of this command.

### Terminal 2: MuJoCo simulator

```bash
cd /path/to/giga-brain-wbc
source local/pico-env.sh
MUJOCO_GL=glfw python deploy/unitree_g1/simulate.py \
    --enable-onscreen --no-enable-offscreen
```

### Terminal 3: G1 controller

```bash
cd /path/to/giga-brain-wbc
source local/pico-env.sh
bash deploy/unitree_g1/deploy.sh \
    sim models/release/unitree_g1_model/exported/policy \
    --input-type zmq_manager \
    --zmq-host localhost --zmq-port 5556
```

Wait for `Init Done`, click the MuJoCo viewer, and press `9` to release the
elastic support band. In the controller terminal press `]` only after the
simulator and PICO stream are ready. Press `O` to stop control.

The main PICO controls are:

- `A+B+X+Y`: start or stop the PICO controller state.
- `A+X`: switch between planner and pose tracking.
- In planner mode, `A+B` selects the next locomotion mode and `X+Y` selects the
  previous one. The sequence starts at `IDLE`, followed by `SLOW_WALK`, `WALK`,
  and `RUN`. Move the left stick to send the selected movement mode; with the
  stick in its dead zone the command is `IDLE`.
- Controller triggers control the corresponding Dex3 hand.
- Right-stick click toggles the MuJoCo elastic band; a double click resets the
  MuJoCo state.

For common simulator keyboard controls, see [Sim2sim deployment](sim2sim.md).

If the PICO manager runs on another workstation, keep Terminal 1 there and set
`--zmq-host` in Terminal 3 to that workstation's reachable IP address. The
manager binds to all interfaces by default.

For PICO teleoperation on a real G1, use [Real G1](real_g1.md), which covers
both same-host and split-host layouts.
