# Robot fights RL lab

[![Two gloved G1 robots in the RSL arena](docs/experiments/fighter/04-boxing.gif)](docs/experiments/fighter/04-boxing.mp4)

[Watch the fight](docs/experiments/fighter/04-boxing.mp4) · [Experiment diary with videos](docs/experiments/fighter/index.html) · [Setup and training](docs/fighter.md)

Two Unitree G1 robots share MuJoCo contact physics. Frozen GigaBrain controllers execute qualified Kimodo-derived punches, a right kick and guard. A separate RL policy learns which skill to request. mjswan displays the live simulation, with keyboard and gamepad controls.

```bash
uv sync --project fighter --locked
uv sync --project simulation --locked
uv run --project fighter python -m fighter.download
uv run --project fighter python -m fighter.gloves
uv run --project fighter python -m fighter.demo
```

This opens continuous practice in a rectangular RSL arena. The [fighter guide](docs/fighter.md) covers a trained opponent, motion generation, qualification, training and paired evaluation. The [HTML diary](docs/experiments/fighter/index.html) preserves unsuccessful experiments as well as improvements, with short explanations and an architecture diagram.

These are simulation candidates. Broad contact robustness, locomotion, perception and hardware commissioning remain separate work. [League technical guide](docs/README.md) · [Editable source projects](docs/repositories.md) · [Media attribution](docs/assets/README.md).
