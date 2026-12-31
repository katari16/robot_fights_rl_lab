<div align="center">

# GigaBrain-WBC-0.5

### A Behavior World Model for Robust Humanoid Whole-Body Tracking with Environment Interaction

[![arXiv](https://img.shields.io/badge/arXiv-2608.18234-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2608.18234)
[![Project Page](https://img.shields.io/badge/Project%20Page-007ec6?logo=googlechrome&logoColor=white)](https://shepherd1226.github.io/gigabrain-wbc-0.5/)
[![HuggingFace Dataset](https://img.shields.io/badge/HuggingFace%20Dataset-3b4252?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/datasets/open-gigaai/GigaBrain-WBC-0.5-TerrainData)

<img src="docs/assets/teaser.png" width="100%" alt="GigaBrain-WBC-0.5: motion tracking, terrain interaction, recovery, and the behavior world model">

</div>

## Overview

**GigaBrain-WBC-0.5** is a behavior world model for robust humanoid whole-body tracking with environment interaction. It learns environment-conditioned dynamics with a Transformer, supporting diverse motion tracking, terrain interaction, and fall recovery.

This repository provides the **Unitree G1 (29-DoF)** and **Maker L01** implementations: Isaac Lab training, ONNX export, MuJoCo benchmarks, and simulation and real-robot deployment with optional PICO teleoperation.

## Get the repository

Clone the repository and enter its root before running any guide:

```bash
git clone git@github.com:open-gigaai/giga-brain-wbc.git
cd giga-brain-wbc
```

## Start here

Choose one workflow and follow its guide. Each guide includes the commands for its own environment.
For a physical robot, complete Sim2sim first and then use the Real G1 guide.
The PICO guide covers headset setup and MuJoCo teleoperation; its real-robot
deployment is documented in Real G1.

| I want to… | Guide |
| --- | --- |
| Run sim2sim deployment | [Sim2sim deployment](docs/sim2sim.md) |
| Run the standard, fall, or terrain benchmark | [Evaluation](docs/evaluation.md) |
| Run on a real G1 | [Real G1](docs/real_g1.md) |
| Deploy Maker L01 | [Maker L01 deployment](docs/maker_l01.md) |
| Prepare PICO teleoperation in simulation | [PICO teleop](docs/pico.md) |
| Train a policy locally | [Native training](docs/training.md) |
| Train in Docker / on multiple GPUs | [Docker training](docs/docker.md) |

## Code structure

```text
giga_brain_wbc/
  config/        Experiment defaults and dataset manifest template
  scripts/       Release downloads and data validation
  learning/      Policy networks, PPO, losses, and callbacks
  envs/          Isaac Lab environments and robot configuration
  motion/        Motion loading and reference processing
  geometry/      Shared rotation and pose operations
  assets/        Training and benchmark robot assets
  utils/         Configuration, export, and joint-order helpers
evaluation/      Benchmark runner, simulation, metrics, and data tools
deploy/
  unitree_g1/     G1 teleop adapter, controller, simulation, and robot assets
  maker_l01/      Maker L01 controller, deployment runtime, and robot assets
  teleop/         Motion-capture transports and shared retargeting
    pico/         PICO acquisition, robot adapter launcher, and ZMQ protocol
    gmr/          Vendored GMR solver with G1 and Maker L01 retargeting
docs/            Usage guides
```

## Citation

If you use this work, please cite:

```bibtex
@article{cheng2026gigabrainwbc,
  title   = {GigaBrain-WBC-0.5: A Behavior World Model for Robust
             Humanoid Whole-Body Tracking with Environment Interaction},
  author  = {Cheng, Ziyang and Tang, Tianshu and Lan, Jinxin and Chen, Xinze and Gong, Yuhan and Liu, Zhichao and Wu, Changzhong and Mao, Yahao and Deng, Zongyan and Ma, Mingxuan and Xi, Huasen and Liu, Yilong and Wu, Yutong and Wang, Xiaofeng and Zhang, Borui and Yu, Bingyao and Wang, Yang and Ye, Yun and Huang, Guan and Jin, Xiaojie and Zhu, Zheng and Lu, Jiwen},
  journal = {arXiv preprint arXiv:2608.18234},
  year    = {2026}
}
```

## License and acknowledgments

Project code is licensed under [Apache-2.0](LICENSE). Third-party code and robot assets retain their licenses in the corresponding files and directories.

We thank the SONIC, Isaac Lab, MuJoCo, Unitree, and GMR teams for their
open-source contributions. Training and benchmark motions are derived from and
processed from four motion-capture datasets:
[Bones-SEED](https://huggingface.co/datasets/bones-studio/seed),
[MotionMillion](https://huggingface.co/datasets/InternRobotics/MotionMillion),
[MotionDecode](https://huggingface.co/datasets/CMRobot/MotionDecode), and
[AMASS](https://amass.is.tue.mpg.de/). The guides explain how to obtain them.
Please follow their licenses and cite the original papers.
