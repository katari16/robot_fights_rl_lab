# Sim2sim deployment

This guide runs the G1 native controller against the bundled MuJoCo simulator.
It is the first deployment check and must pass before [PICO teleoperation](pico.md)
or [real G1 deployment](real_g1.md). The same controller binary is used for
simulation and hardware; `sim` selects loopback DDS and disables the hardware
CRC check.

## 1. Install the deployment environment

The installer detects the platform automatically and selects the matching
TensorRT version:

| Host | TensorRT |
| --- | --- |
| x86_64 desktop | **10.13.x** |
| Jetson / G1 Orin (aarch64) | **10.7.x** |

> **Warning:** A mismatched TensorRT version can produce incorrect inference
> results and unsafe robot motion. The installer checks the detected version
> and stops with an error on a mismatch. `WBC_ALLOW_UNTESTED_TENSORRT=1`
> bypasses this check for debugging only; never use it for robot deployment.

Download and extract the matching TensorRT TAR package from the
[TensorRT downloads](https://developer.nvidia.com/tensorrt/download/10x) page:

```bash
sudo apt-get install -y pv
pv TensorRT-10.13*.tar.gz | tar -xz -f -   # x86_64 desktop
# pv TensorRT-10.7*.tar.gz | tar -xz -f -  # Jetson / G1 Orin
```

Move the extracted directory to your home directory and add it to `~/.bashrc`:

```bash
mv TensorRT-10.13*/ "$HOME/TensorRT-10.13"   # x86_64 desktop
# mv TensorRT-10.7*/ "$HOME/TensorRT-10.7"   # Jetson / G1 Orin

# x86_64 desktop:
echo 'export TensorRT_ROOT="$HOME/TensorRT-10.13"' >> ~/.bashrc
# Jetson / G1 Orin:
# echo 'export TensorRT_ROOT="$HOME/TensorRT-10.7"' >> ~/.bashrc
source ~/.bashrc
```

For G1 onboard deployment, flash JetPack 6 before running the installer. Use
the [JetPack 6 flashing guide](https://nvlabs.github.io/GR00T-WholeBodyControl/references/jetpack6.html)
only for that hardware operation; the commands below configure this repository
after the Orin has rebooted.

Run the installer from the repository root:

```bash
cd /path/to/giga-brain-wbc
bash deploy/unitree_g1/scripts/install_deploy.sh --with-sim
```

`--with-sim` also creates `.venv-deploy` and installs the Python/MuJoCo/Unitree
Python environment. Without it, the installer only builds the C++ controller
runtime and writes `local/deploy-env.sh`. On Jetson/Orin it also configures the
DLA library paths.

Activate the environment in every deployment terminal:

```bash
source local/deploy-env.sh
source .venv-deploy/bin/activate   # only when installed with --with-sim
```

For on-screen visualization on a directly connected display or over VNC, use
`MUJOCO_GL=glfw`; for headless rendering use `MUJOCO_GL=egl` with
`--no-enable-onscreen --enable-offscreen`.

If CUDA is installed outside `/usr/local/cuda`, set `CUDAToolkit_ROOT` to the
directory containing `bin/nvcc` and run the installer again.

## 2. Prepare a policy, motion files, and the optional planner

Released policies are published in `open-gigaai/GigaBrain-WBC-0.5` and released
data in `open-gigaai/GigaBrain-WBC-0.5-TerrainData`. You can download on any
machine with Python and
network access, including the Orin. If the machine was installed with
`--with-sim`, use its `.venv-deploy`; otherwise install the download helper in
any Python 3.11 environment, or download on another machine and copy the files.

Install the download helper in the deployment environment:

```bash
cd /path/to/giga-brain-wbc
source local/deploy-env.sh
source .venv-deploy/bin/activate
python -m pip install -e ".[download]"
```

Download the released policy:

```bash
python giga_brain_wbc/scripts/download_release.py --checkpoint unitree_g1_model
```

A local checkout should contain, for example:

```text
models/release/unitree_g1_model/
  checkpoint.pt
  model_config.yaml
  exported/
    policy_encoder.onnx
    policy_decoder.onnx
deploy/unitree_g1/reference/
  Kpop/
  come_up_50cm_box_R_001__A500/
```

Only the two ONNX files are needed at runtime. Pass the export prefix
`models/release/unitree_g1_model/exported/policy`; `deploy.sh` loads
`<prefix>_encoder.onnx` and `<prefix>_decoder.onnx`.

The same form covers a policy you trained yourself. Exporting a run's `last.pt`
produces `logs_rl/.../<run>/exported/model_step_XXXXXX_encoder.onnx` (and a
matching `model_step_XXXXXX.pt`), so pass
`logs_rl/.../<run>/exported/model_step_XXXXXX`. Run directories, `exported/`
directories, and single ONNX files are also accepted.

The second `deploy.sh` argument is the policy export. The optional third
argument is the reference-motion directory and defaults to
`deploy/unitree_g1/reference`; only keyboard reference replay uses it. Pass
`--obs-config <path>` to use a custom observation configuration.

Planner control is optional for replay, but the planner keyboard mode and PICO
`zmq_manager` control need the planner model. Download it in the same
environment used for the policy:

```bash
python giga_brain_wbc/scripts/download_release.py --planner
```

The file is written to `deploy/unitree_g1/models/planner.onnx`. If the
controller runs on a
different machine, copy the policy directory and planner file to the same paths
there. Reference replay still works without the planner.

## 3. Start MuJoCo and the controller

Open two terminals on the machine that will run the simulator (a desktop
workstation, or an Orin installed with `--with-sim`). In terminal 1, start
MuJoCo:

```bash
cd /path/to/giga-brain-wbc
source local/deploy-env.sh
source .venv-deploy/bin/activate
MUJOCO_GL=glfw python deploy/unitree_g1/simulate.py \
    --enable-onscreen --no-enable-offscreen
```

In terminal 2, start the controller:

```bash
cd /path/to/giga-brain-wbc
source local/deploy-env.sh
source .venv-deploy/bin/activate
bash deploy/unitree_g1/deploy.sh \
    sim models/release/unitree_g1_model/exported/policy
```

Wait for `Init Done`. The first start converts the ONNX files into local
TensorRT caches. In the controller terminal press `]` to start control. Click
the MuJoCo viewer before using its keys.

For a no-window startup check, use this simulator command instead:

```bash
cd /path/to/giga-brain-wbc
source local/deploy-env.sh
source .venv-deploy/bin/activate
MUJOCO_GL=egl python deploy/unitree_g1/simulate.py \
    --no-enable-onscreen --enable-offscreen
```

## 4. Keyboard controls

The controller terminal and the MuJoCo viewer receive different keys.

| Where | Key | Action |
| --- | --- | --- |
| Controller terminal | `]` | Start control |
| Controller terminal | `O` | Stop control |
| Controller terminal | `P` / `N` | Previous / next reference motion |
| Controller terminal | `T` | Play the selected reference motion |
| Controller terminal | `R` | Reset the selected motion to frame 0 |
| Controller terminal | `Enter` | Switch between replay and planner |
| Controller terminal | `W` / `S` | Planner forward / backward |
| Controller terminal | `A` / `D` | Planner forward while turning left / right |
| Controller terminal | `,` / `.` | Planner strafe left / right |
| Controller terminal | `1`–`8` | Select a planner motion style |
| Controller terminal | `Q` / `E` | Change the heading |
| Controller terminal | `I` | Reinitialize the reference heading |
| MuJoCo viewer | `9` | Toggle the elastic support band (release it once the viewer is ready) |
| MuJoCo viewer | `Backspace` | Restore the initial MuJoCo state |

Press `9` again to attach the support band. Use `Backspace` after a fall or
when starting another trial. Stop both processes with `Ctrl+C` after control
has been stopped.
