# Robot fights RL lab

[![RoboStriker G1 fighters in contact physics](docs/experiments/robostriker/00-release.gif)](docs/experiments/robostriker/00-release.mp4)

[Watch the released fighter](docs/experiments/robostriker/00-release.mp4) · [Boxing experiment diary](docs/experiments/robostriker/index.html) · [RoboStriker setup and training](docs/robostriker.md) · [Experimental checkpoints](fighter/checkpoints/robostriker/README.md)

The current experiment reproduces RoboStriker's released controller with the authors' boxing URDF and collision geometry in Isaac Lab. A local strategy learner trains against frozen original and historical opponents while retaining the motion prior and decoder. The diary records measured results and failed candidates. Matching the paper's numbers remains unverified because its comparison checkpoints and benchmark driver are absent from the preview.

Six local experiments completed 145 million additional simulation steps. The final candidate scored 52.03% against a 50.60% baseline on unused seeds, with a score-difference interval of −0.46 to +3.34 percentage points. No candidate passed both acceptance stages, so the released policy remains the baseline. Two experimental checkpoints are available for replay and further training.

The next experiment trains contact specialists and a separate RL skill selector above their frozen actors. See the [skill-selection guide](docs/robostriker_skills.md) and [training diary](docs/experiments/robostriker/skills/index.html) for the architecture, checkpoints and measured progress.

The earlier stack places two Unitree G1 mode 15 robots in shared contact physics in mjlab on the GPU, with official CAD contact shells and WBC-AGILE delayed motor dynamics. Frozen GigaBrain controllers execute qualified Kimodo-derived punches, a right kick and guard. A separate RL policy learns which skill to request. mjswan displays that simulation, with keyboard and gamepad controls. [Contact test](docs/experiments/fighter/07-mode15-agile.mp4) · [Earlier diary](docs/experiments/fighter/index.html) · [Geometry and actuators](docs/g1_physics.md).

```bash
uv sync --project fighter --extra mjlab --locked
uv sync --project simulation --locked
uv run --project fighter --extra mjlab python -m fighter.download
uv run --project fighter --extra mjlab python -m fighter.gloves
uv run --project fighter --extra mjlab python -m fighter.cad
uv run --project fighter --extra mjlab python -m fighter.demo
```

This opens continuous practice in a rectangular RSL arena. The [fighter guide](docs/fighter.md) covers a trained opponent, motion generation, qualification, training and paired evaluation. The [HTML diary](docs/experiments/fighter/index.html) preserves unsuccessful experiments as well as improvements, with short explanations and an architecture diagram.

These are simulation candidates. Broad contact robustness, locomotion, perception and hardware commissioning remain separate work. [League technical guide](docs/README.md) · [Editable source projects](docs/repositories.md) · [Media attribution](docs/assets/README.md).
