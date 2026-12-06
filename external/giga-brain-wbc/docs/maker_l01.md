# Maker L01 deployment

This guide builds and runs the Maker L01 controller in MuJoCo simulation and on
the physical robot. Run every command from the repository root.

Policy training and export for L01 are covered in [Native training](training.md);
this guide starts from a configured workspace.

## Models

The L01 policies are released under `models/release/maker_l01_model/`:

```text
models/release/maker_l01_model/
  amp_terrain.onnx     AMP locomotion policy for the base walking states
  policy_encoder.onnx  GIGA-WBC reference encoder
  policy_decoder.onnx  GIGA-WBC action decoder
```

Download them, then link them into the Mod asset folders:

```bash
python giga_brain_wbc/scripts/download_release.py --checkpoint maker_l01_model
bash deploy/maker_l01/scripts/link_models.sh
```

Each Mod loads files from its own `assets/` directory, so `link_models.sh`
creates relative symlinks into the release directory. Rerun it after moving the
release directory or on a new machine.

## Prerequisites

```bash
test -f /opt/ros/humble/setup.bash
test -f /opt/maker_l01_ros2/setup.bash
pgrep -af hardware_l01
ls -l /dev/input/js* /dev/ttyCRSF 2>/dev/null
```

No other `hardware_l01` process may be running when this project starts.

## Build

```bash
bash deploy/maker_l01/scripts/build.sh
bash deploy/maker_l01/scripts/install_giga_wbc.sh --install
```

To use a separate Python interpreter for the L01 adapter:

```bash
export GIGA_WBC_PICO_PYTHON=/path/to/python
bash deploy/maker_l01/scripts/install_giga_wbc.sh --install
```

Use `--check` to verify dependencies without installing packages. On the PICO
capture host, install the shared capture environment as described in
[PICO teleoperation](pico.md):

```bash
bash deploy/teleop/pico/install.sh
```

## MuJoCo simulation

Start with keyboard input and ROS Domain ID `10`:

```bash
bash deploy/maker_l01/scripts/sim_giga_wbc.sh 10 keyboard
```

Running the launcher without arguments also starts keyboard mode on Domain ID
`10`. Once `input candidate ready; accepting commands: keyboard` appears, press
keys directly in the focused terminal. Do not type commands or press Enter.

Start with gamepad input:

```bash
bash deploy/maker_l01/scripts/sim_giga_wbc.sh 10 gamepad /dev/input/jsBattleDragon
```

If the gamepad uses another device path:

```bash
ls -l /dev/input/js*
bash deploy/maker_l01/scripts/sim_giga_wbc.sh 10 gamepad /dev/input/js0
```

## Physical robot

Run the launcher as a regular user. Before the first run, grant the current
shell real-time scheduling permission:

```bash
sudo prlimit --pid "$$" --rtprio=99:99
```

Grant access to the gamepad when using gamepad input:

```bash
sudo setfacl -m u:"$USER":rw /dev/input/jsBattleDragon
```

Store the robot's ROS Domain ID once on each host:

```bash
read -rp "ROS Domain ID: " domain_id
printf '%s\n' "$domain_id" > deploy/maker_l01/.robot_domain_id
```

Using `auto` reads the Domain ID from `ROS_DOMAIN_ID` or
`deploy/maker_l01/.robot_domain_id`. Start the shared PICO capture process below
before launching the robot. The physical-robot launcher powers the motors and
starts the L01 adapter and reference bridge automatically:

```bash
bash deploy/maker_l01/scripts/real_giga_wbc.sh \
    <network_interface|--local> <domain_id|auto> <keyboard|gamepad> \
    [joystick_device]
```

Start with keyboard input:

```bash
bash deploy/maker_l01/scripts/real_giga_wbc.sh --local auto keyboard
```

Start with gamepad input:

```bash
bash deploy/maker_l01/scripts/real_giga_wbc.sh --local auto gamepad \
    /dev/input/jsBattleDragon
```

For ROS communication across hosts, use the verified robot network interface:

```bash
bash deploy/maker_l01/scripts/real_giga_wbc.sh <network_interface> auto keyboard
```

Physical-robot runs require an explicit `keyboard` or `gamepad` mode. Keyboard
input is read from the terminal that started the launcher. Use
`ls -l /dev/input/js*` to find a different gamepad path.

## Controls

| Action | Gamepad | Keyboard |
| --- | --- | --- |
| Move forward/backward | Left stick vertical | `W` / `S` |
| Move left/right | Left stick horizontal | `A` / `D` |
| Turn left/right | D-pad horizontal | `Q` / `E` |
| Stop motion | Release the sticks | `Space` |
| Initial pose (`pd_brake`) | RB+B | `p` |
| Stand/walk (`normal`) | RB+X | `n` |
| Zero torque (`zero_torque`) | RB+A | `z` |
| Enter GIGA_WBC | LB+RB+X | `g` |
| Reset GIGA_WBC heading | X | - |

Hold the keyboard motion keys while moving. Press and release lowercase state
keys to avoid repeated transitions.

After entering GIGA_WBC, the PICO operator must hold the neutral reference pose:

1. Enable Body Tracking and start Send in the PICO application.
2. Press and release `A+B+X+Y`.
3. Wait for calibration to complete.
4. Press and release `A+X` to enable live pose control.

## PICO adapter

Start the shared raw publisher in a separate terminal on the L01 host or a
PICO capture workstation:

```bash
source local/pico-env.sh
python deploy/teleop/pico/teleop.py --port 5555
```

The L01 adapter connects to `localhost:5555` by default. For a separate capture
host, set its address before running the physical-robot launcher:

```bash
export GIGA_WBC_PICO_HOST="<capture_host_ip>"
export GIGA_WBC_PICO_PORT=5555
```

The physical-robot launcher starts `deploy/maker_l01/teleop.py` and
`deploy/maker_l01/scripts/pico_bridge_node.py` automatically. For simulation,
start them in a separate terminal with the same ROS Domain ID:

```bash
bash deploy/maker_l01/scripts/giga_wbc_services.sh
```

The adapter retains L01's native FK calibration, head control, button modes,
and 11-frame windows at 50 Hz. It uses the shared raw PICO protocol; the Mod
contains only the controller and policy integration. Do not start a second
adapter or bridge alongside the automatic services.

The standalone adapter command is
`python deploy/maker_l01/teleop.py --pico-host <capture_host_ip> --pico-port 5555`;
it requires the L01 Python dependencies installed by `install_giga_wbc.sh`.
Enable Body Tracking and Send before pressing ABXY: the shared publisher sends
buttons only with valid body frames.

## Safety

- The physical-robot launcher powers the motors immediately. For a first
  deployment, policy change, or different robot, securely suspend the robot with
  its feet and limbs clear of people and obstacles.
- Use a support structure, straps, and attachment points rated for both the
  robot's weight and dynamic loads. Keep the support attached until suspended
  testing is complete.
- Perform ground testing only on a level, open site. Remove cables, steps, and
  fragile objects, and reserve enough space for a fall.
- Use at least two trained people: one operator and one observer responsible for
  emergency power-off. Verify that the emergency stop or main power switch is
  immediately accessible. Do not rely on `Ctrl+C` as the only safety measure.
- Before power-on, verify the robot identity, ROS Domain ID, network interface,
  and input device to avoid controlling another robot.
- While the robot is suspended, verify the `pd_brake`, `normal`, and
  `zero_torque` transitions before attempting small, low-speed movements. Stop
  and remove power immediately if the robot oscillates, assumes an unexpected
  pose, responds late, or loses communication.
- Keep the PICO operator and all observers outside the robot's motion envelope.
  Complete neutral-pose calibration before starting with small movements.
- Do not enter joint pinch points or work beneath the robot until power is fully
  removed.

## Shutdown

Press `Esc` to exit keyboard-controlled simulation. In other modes, press
`Ctrl+C` in the launcher terminal. Stop the shared PICO publisher in its own
terminal. After a physical-robot run, confirm that
`motor power off` appears, then verify that no related process remains:

```bash
pgrep -af 'hardware_l01|control_node|remote_controller|pico_bridge_node|teleop.py'
```
