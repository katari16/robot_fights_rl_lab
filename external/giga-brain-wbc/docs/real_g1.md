# Real G1

There are two controller deployment modes. Choose one; the sections below are
alternatives, not steps that must be run in sequence.

| Deployment mode | Workstation | G1 onboard computer | Network link |
| --- | --- | --- | --- |
| Workstation control | Policy inference and controller | Unitree DDS only | Workstation wired to G1 |
| Onboard control | Nothing required after setup | Policy inference and controller | Orin wired to G1 |

The first two sections use keyboard input. The third section adds PICO
teleoperation to either deployment mode.

Before any real-robot run, complete [Sim2sim deployment](sim2sim.md) on the
machine that will run policy inference. It builds the controller and checks the
policy files. For PICO, also complete the bridge installation and headset setup
in [PICO teleoperation](pico.md) on the machine that receives PICO frames. Do
not run the MuJoCo terminals from that guide for a real-robot session.

## 1. Workstation control over Ethernet (keyboard)

This mode runs the policy and native controller on the workstation. Install the
deployment environment with `--with-sim` from [Sim2sim deployment](sim2sim.md),
connect the workstation's Ethernet cable directly to the G1, and run the
controller. `real` auto-detects the interface with a Unitree `192.168.123.x`
address:

```bash
cd /path/to/giga-brain-wbc
source local/deploy-env.sh
source .venv-deploy/bin/activate
bash deploy/unitree_g1/deploy.sh \
    real models/release/unitree_g1_model/exported/policy \
    --input-type keyboard
```

If auto-detection picks the wrong interface, pass the interface name (for
example `enp5s0`) or a local IP address instead of `real`. Use `ip -br addr`
to inspect the available interfaces.

See [Sim2sim deployment](sim2sim.md#2-prepare-a-policy-motion-files-and-the-optional-planner)
for locally trained exports and the optional reference-motion argument.

Keep the robot supported, make sure the operator can reach the stop key, and
press `]` only after the robot is in a safe starting state. Stop with `O`
before ending the process.

## 2. G1 onboard control (keyboard)

Install the Orin deployment environment from [Sim2sim deployment](sim2sim.md)
on the G1 onboard computer. Download the policy files and reference motions on
the Orin (or copy them) to the same paths in the Orin checkout. If planner
control or PICO input will be used, also download or copy
`deploy/unitree_g1/models/planner.onnx`.

The controller still runs locally on the Orin. `real` only tells Unitree DDS
which network interface is connected to the robot's internal
`192.168.123.x` network; it does not connect to a remote controller:

```bash
cd /path/to/giga-brain-wbc
source local/deploy-env.sh
bash deploy/unitree_g1/deploy.sh \
    real models/release/unitree_g1_model/exported/policy \
    --input-type keyboard
```

If auto-detection fails, pass the wired interface name (for example `eth0`) or
its local IP address instead of `real`. Use `ip -br addr` to inspect the
available interfaces.

Real-robot control does not need the Python/MuJoCo environment; only the C++
controller and `local/deploy-env.sh` are required for this command. The keyboard
is read from the Orin controller terminal. Press `]` to start and `O` to stop
after the robot is safe.

## 3. PICO teleoperation

The PICO receiver and G1 retargeting program is
`deploy/teleop/pico/teleop_manager.py`. It can run on the same machine as the
main policy and controller, or on a separate machine:

- Same host: run both programs on the workstation connected to the G1, or run
  both on the G1 onboard computer.
- Split host: run PICO receiving and retargeting on a workstation, while the
  G1 onboard computer runs policy inference and robot control.

Complete the PICO bridge installation and headset setup from [PICO
teleoperation](pico.md) on the host that receives the PICO frames. The PICO
host needs the `pico-env` environment; the controller host needs its own
deployment environment. Download the planner as described in
[Sim2sim deployment](sim2sim.md#2-prepare-a-policy-motion-files-and-the-optional-planner)
and put it at `deploy/unitree_g1/models/planner.onnx` on the controller host.
PICO requires this file even if you switch to pose tracking immediately: the
`zmq_manager` input cannot run without a planner.

### Same host

Run both programs on the machine that receives the PICO frames and also drives
the robot: either the workstation wired to the G1, or the G1 onboard computer.
Install the PICO bridge on that machine first. The commands below are the same
on both hosts because `local/pico-env.sh` sources `local/deploy-env.sh`, so the
controller terminal gets its runtime paths without a separate deployment
environment.

In one terminal, start PICO capture and G1 retargeting:

```bash
cd /path/to/giga-brain-wbc
source local/pico-env.sh
python deploy/teleop/pico/teleop_manager.py \
    --robot g1 --port 5556 --human-height 1.75
```

In a second terminal, start the controller:

```bash
cd /path/to/giga-brain-wbc
source local/pico-env.sh
bash deploy/unitree_g1/deploy.sh \
    real models/release/unitree_g1_model/exported/policy \
    --input-type zmq_manager \
    --zmq-host localhost --zmq-port 5556
```

If auto-detection picks the wrong interface, replace `real` with the wired
interface name or its local IP address.

### Split host: PICO on workstation, policy on G1

Keep the PICO manager command from the previous section running on the
workstation. On the G1 controller command, replace:

```text
--zmq-host localhost
```

with:

```text
--zmq-host WORKSTATION_IP
```

where `WORKSTATION_IP` is the workstation address reachable from the G1. On the
G1, source `local/deploy-env.sh` before starting the controller. The manager
binds to all interfaces and continues to publish on port `5556`.

The main PICO controls are:

- `A+B+X+Y`: start or stop the PICO controller state.
- `A+X`: switch between planner and pose tracking.
- In planner mode, `A+B` selects the next locomotion mode and `X+Y` selects the
  previous one. The sequence starts at `IDLE`, followed by `SLOW_WALK`, `WALK`,
  and `RUN`. Move the left stick to send the selected movement mode; with the
  stick in its dead zone the command is `IDLE`.
- Controller triggers control the corresponding Dex3 hand.

Keep the robot supported during startup and have a safety operator at the
controller terminal. Stop with `O` before ending the controller. Stop PICO and
the controller separately with `Ctrl+C` only after the robot is stable.

## Safety and troubleshooting

If LowState is not received, check the wired interface, the cable, robot power,
and the Unitree DDS network before trying again. For split-host PICO, also
check that the controller uses the workstation's reachable IP and that port
`5556` is reachable between the two machines.
