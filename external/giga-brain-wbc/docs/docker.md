# Docker training

This guide runs Isaac Lab training inside the repository image. It is useful
when the host does not already have the native training environment or when
the same image must be used on several GPU machines. Docker, NVIDIA Container
Toolkit, and a working `docker run --gpus all` setup are required.

## 1. Build the image

From the repository root, build the image:

```bash
cd /path/to/giga-brain-wbc
docker build -t giga-brain-wbc:0.5 .
```

Create host directories for outputs and data:

```bash
cd /path/to/giga-brain-wbc
mkdir -p outputs data
```

The repository mount below lets the container use the current checkout. Omit
that mount when you intentionally want to run the copy baked into the image.

## 2. Open a GPU-enabled container

```bash
cd /path/to/giga-brain-wbc
docker run --rm -it --gpus all --network host --ipc host \
    -v "$PWD:/workspace/giga-brain-wbc" \
    -v "$PWD/outputs:/outputs" \
    giga-brain-wbc:0.5 bash
```

Run the remaining commands inside the container. This checks GPU access and
the Isaac Lab/PyTorch imports before preparing data:

```bash
cd /workspace/giga-brain-wbc
nvidia-smi
python -c "import torch, isaaclab; print(torch.__version__)"
```

## 3. Prepare training data

Download the training tree from the dataset repository
`open-gigaai/GigaBrain-WBC-0.5-TerrainData`:

```bash
python giga_brain_wbc/scripts/download_release.py --training-data
```

Validate the paths:

```bash
python giga_brain_wbc/scripts/check_data.py
```

If you already have the data locally, keep it under the mounted `data/`
directory. The manifest paths must exist inside the container.

## 4. Run training

Once the container is running, the training commands are the same as native
training. Use the corresponding sections in [Training](training.md):

- [Standard training and checkpoint fine-tuning](training.md#standard-training)
- [Multi-GPU and multi-node training](training.md#multi-gpu-and-multi-node-training)
- [W&B logging](training.md#wb-logging)
- [Local debug run](training.md#local-debug-run)
- [Export a checkpoint](training.md#6-export-a-checkpoint)

Run those commands from `/workspace/giga-brain-wbc` inside the container. The
container image already provides the Isaac Sim Python launcher and the
training dependencies, so no second environment activation is needed.

## 5. Docker-specific distributed setup

For multi-node training, use the same image on every node and start each
container with `--gpus all --network host --ipc host`. Mount the dataset
manifest, its referenced data, and the shared output directory at the same
container paths on every node. The path assigned to `WBC_DATASETS` must be a
path inside the container, not only a host path.

The distributed launcher uses `MASTER_PORT` for the TCP rendezvous between
the processes. All nodes use the same free port, and that port must be
reachable on rank 0. The launcher defaults to `29588`; set `MASTER_PORT` only
when another job already uses that port.

The Dockerfile sets the Isaac Sim consent variables. Direct Accelerate
commands do not require any additional repository launcher. Set NCCL variables
according to the network configuration of the cluster.
