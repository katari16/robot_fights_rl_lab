# Native training

This guide covers Unitree G1 and Maker L01 training with Isaac Sim and Isaac
Lab installed directly on the host. Use [Docker training](docker.md) when you
want an isolated image or distributed jobs.

Training currently targets Ubuntu 22.04 or newer, Python 3.11, an NVIDIA driver
compatible with CUDA 12.8, Isaac Sim 5.1.0, and Isaac Lab 2.3.2. Run the
commands below from the repository root unless a command says otherwise.

## 1. Install Isaac Sim and Isaac Lab

Follow the [Isaac Lab 2.3.2 installation guide](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/index.html),
using its [Isaac Sim Pip Package installation](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/pip_installation.html)
path. Keep the versions listed above and complete the verification step in the
official guide before continuing.

## 2. Activate the environment and install this repository

Activate the Python environment created by the official guide before running
the commands below. Repeat the matching activation block whenever you open a
new training terminal.

Complete the Isaac Sim license prompt and any system package steps shown in
the official guide before returning here.

If you used the Conda setup from the official guide:

```bash
cd /path/to/giga-brain-wbc
conda activate env_isaaclab
```

If you used its venv or uv setup:

```bash
cd /path/to/giga-brain-wbc
source /path/to/env_isaaclab/bin/activate
```

```bash
python -m pip install -e ".[training,download]"
```

Verify CUDA and Isaac Lab imports before downloading data:

```bash
python -c "import torch, isaaclab; print(torch.__version__, torch.cuda.is_available())"
```

The second value must be `True` for a CUDA training run.

## 3. Prepare training data

The manifest in `giga_brain_wbc/config/dataset/dataset.yaml` reads two trees
below the repository-relative `data/` directory.

### Terrain data

Published in the Hugging Face dataset repository
`open-gigaai/GigaBrain-WBC-0.5-TerrainData`. To use a mirror or a different
release, set `GIGA_BRAIN_WBC_HF_REPO` (data) or `GIGA_BRAIN_WBC_CHECKPOINT_REPO`
(models).

```bash
python giga_brain_wbc/scripts/download_release.py --training-data
```

This downloads `bundles/data.tar` (459 MB), verifies its checksum, and extracts
it over the repository root, filling `data/data_terrain` (motions, terrain
meshes, and terrain type annotations) and `data/data_exclude` (the exclusion
lists). The archive holds ~29k small files; extracting it is much faster than
transferring them one by one. Re-running the command skips a tree that is
already in place, and `--force` re-extracts it.

### Flat data

The flat tree is retargeted from Bones-SEED, which cannot be redistributed.
Download the G1 retargeted CSVs (29 DOF, 120 FPS) from
[Bones-SEED](https://huggingface.co/datasets/bones-studio/seed) and convert
them:

```bash
python -m giga_brain_wbc.scripts.convert_bones_csv_to_motion_lib \
    --input /path/to/bones_seed/g1/csv \
    --output data/data_flat \
    --fps 30 --fps_source 120 --individual --num_workers 16
```

### Validate

```bash
python giga_brain_wbc/scripts/check_data.py
```

Continue only when the checker prints `Validated paths`. The manifest paths are
relative to the repository root, so run the commands from there.

## 4. Choose and check a recipe

| Recipe | Trains |
| --- | --- |
| `exp=tracking` | Flat-ground motion tracking |
| `exp=recovery` | Fall recovery |
| `exp=terrain` | Terrain interaction |
| `exp=terrain_recovery` | Terrain interaction and recovery |
| `exp=l01` | Maker L01 tracking |

Replace `tracking` with another recipe when needed.

The released `models/release/unitree_g1_model` is trained in two stages:
`exp=recovery` first, then `exp=terrain_recovery` initialized from the stage-1
checkpoint. We recommend 24 x RTX 5090 GPUs for both stages.

Each recipe already sets its own `num_envs` (3072 for `exp=tracking`, 512 for the
terrain recipes), so you normally do not need to pass it.

## 5. Start a training run

All commands below use the active Isaac Lab environment from step 2 and run
from the repository root. The main tracking recipe is `exp=tracking`; use
`exp=recovery`, `exp=terrain`, or `exp=terrain_recovery` for the other G1
recipes. Use `exp=l01` for Maker L01.

### Standard training

Using the full dataset described by a manifest, run the standard single-GPU
tracking configuration:

```bash
export WBC_DATASETS=/path/to/dataset.yaml

python -m giga_brain_wbc.train \
    exp=tracking \
    headless=true
```

The manifest is the supported way to select motion datasets. Keep all motion
and terrain paths used by the training job in that file. The repository also
contains `giga_brain_wbc/config/dataset/dataset.yaml` as the default manifest;
set `WBC_DATASETS` explicitly when using a prepared dataset file elsewhere.

Fine-tune from a compatible checkpoint by loading its model weights into a new
run:

```bash
python -m giga_brain_wbc.train exp=tracking \
    checkpoint=/path/to/checkpoint.pt
```

To continue an interrupted run, restore its optimizer, scheduler, trainer
state, and environment state as well:

```bash
python -m giga_brain_wbc.train exp=tracking \
    checkpoint=/path/to/run/last.pt ++resume=true
```

### Multi-GPU and multi-node training

The commands below call Accelerate directly. Keep the `WBC_DATASETS` and
other data settings from the standard training example. For L01, select
`exp=l01` and pass a compatible checkpoint as shown in the
[local debug example](#local-debug-run).

These are the launcher's input names, not names guaranteed by every cluster
scheduler. If a scheduler provides names such as `NODE_RANK`, `NNODES`, or a
host-list variable, map them to the variables used by the command below.
Here, `WORLD_SIZE` is the machine count and `RANK` is the machine rank; some
platforms use `WORLD_SIZE` and `RANK` for individual processes instead.

Single node with eight GPUs:

```bash
export NPROC_PER_NODE=8

python -m accelerate.commands.launch \
    --num_processes="$NPROC_PER_NODE" \
    giga_brain_wbc/train.py \
    exp=tracking \
    headless=true
```

For multiple nodes, run the same command on every node, changing `RANK` and
keeping `MASTER_ADDR` set to the reachable address of rank 0:

```bash
export WORLD_SIZE=8
export RANK=0                         # set to 0, ..., 7 on each node
export MASTER_ADDR=<rank-0-address>
export MASTER_PORT=${MASTER_PORT:-29588}
export NPROC_PER_NODE=8

python -m accelerate.commands.launch \
    --multi_gpu \
    --same_network \
    --num_machines="$WORLD_SIZE" \
    --num_processes="$((WORLD_SIZE * NPROC_PER_NODE))" \
    --machine_rank="$RANK" \
    --main_process_ip="$MASTER_ADDR" \
    --main_process_port="$MASTER_PORT" \
    giga_brain_wbc/train.py \
    exp=tracking \
    headless=true
```

Set `WBC_OUTPUT_ROOT` to a shared writable directory and pass matching
`base_dir` and `wandb.wandb_dir` overrides when the ranks share outputs. Set
NCCL variables according to the cluster network. The launch command is kept
explicit so that you can map your cluster scheduler's variables and choose the
number of GPUs per machine.

### W&B logging

W&B is disabled by default. Enable it and choose the project and entity with
the current configuration keys:

```bash
python -m giga_brain_wbc.train exp=tracking \
    use_wandb=true \
    project_name=my_project \
    wandb.wandb_entity=my_team
```

The W&B API key should be supplied through `WANDB_API_KEY` or the machine's
secret manager. The W&B project name is taken from `project_name`; use
`wandb.wandb_entity` for the entity. Use offline mode when the training
machine has no network:

```bash
WANDB_MODE=offline \
python -m giga_brain_wbc.train exp=tracking use_wandb=true
```

Disable logging explicitly with `use_wandb=false` (the default).

### Local debug run

Use a small environment and a short run to verify a new installation. For G1:

```bash
python -m giga_brain_wbc.train exp=tracking \
    num_envs=16 headless=false \
    ++manager_env.commands.motion.motion_lib_cfg.override_num_motions_to_load=16 \
    ++algo.config.num_learning_iterations=100 \
    ++callbacks.model_save.save_frequency=1 \
    ++callbacks.model_save.save_last_frequency=1
```

For L01, use the same debug settings with a compatible G1 checkpoint:

```bash
python -m giga_brain_wbc.train exp=l01 \
    checkpoint=/path/to/g1/checkpoint.pt \
    num_envs=16 headless=false \
    ++manager_env.commands.motion.motion_lib_cfg.override_num_motions_to_load=16 \
    ++algo.config.num_learning_iterations=100 \
    ++callbacks.model_save.save_frequency=1 \
    ++callbacks.model_save.save_last_frequency=1
```

`headless=false` requires a working display. Use `headless=true` on a remote
machine without a display.

Common overrides are:

| Override | Purpose |
| --- | --- |
| `exp=tracking`, `recovery`, `terrain`, `terrain_recovery`, `l01` | Select the training recipe. |
| `num_envs=512` | Override the default parallel environments per process (3072 for tracking, 512 for terrain). |
| `headless=true` | Disable the viewer for normal training. |
| `seed=0` | Set the training seed. |
| `++manager_env.commands.motion.motion_lib_cfg.override_num_motions_to_load=1024` | Limit the number of motion files loaded. |
| `++algo.config.num_learning_iterations=100000` | Set the number of PPO learning iterations. |
| `++algo.config.num_steps_per_env=24` | Set rollout steps collected per environment. |
| `++algo.config.num_learning_epochs=5` | Set PPO optimization epochs per rollout. |
| `++callbacks.model_save.save_frequency=2000` | Set regular checkpoint frequency. |
| `++callbacks.model_save.save_last_frequency=50` | Set `last.pt` checkpoint frequency. |

Training outputs are written below `logs_rl/`, grouped by `project_name`.

## 6. Export a checkpoint

Export a checkpoint in the same environment. Keep the matching
`model_config.yaml` beside it:

```bash
python -m giga_brain_wbc.export /path/to/run/last.pt \
    --config /path/to/run/model_config.yaml
```

Without `--output`, the export is named after the checkpoint's training
iteration, for example `exported/model_step_XXXXXX_encoder.onnx`,
`exported/model_step_XXXXXX_decoder.onnx`, and a matching
`model_step_XXXXXX.pt` is created beside `last.pt`. Pass the G1 export prefix
to evaluation or deployment:

```bash
python -m evaluation.run standard \
    --checkpoint /path/to/run/exported/model_step_XXXXXX --limit 1
```

`--output` overrides the prefix, for example
`--output models/my_policy/exported/policy`.

L01 uses the same export command with its matching `model_config.yaml`.
Use [Maker L01 deployment](maker_l01.md) for L01 deployment.
