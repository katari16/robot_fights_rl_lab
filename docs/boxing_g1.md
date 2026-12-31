# G1 boxing model

HoloBoxing publishes a [red glove G1 URDF](https://huggingface.co/datasets/HorizonRobotics/HoloMotion_assets/blob/094fac0cd9f3a69ea8f65372c5ddef9836b4bffb/holoboxing/29dof/g1_29dof_mode_15_boxing_gloves_red.urdf) and the corresponding blue variant in its [robot assets](https://huggingface.co/datasets/HorizonRobotics/HoloMotion_assets/tree/094fac0cd9f3a69ea8f65372c5ddef9836b4bffb/holoboxing).

The inspected revision has 29 revolute joints, mode-15 joint limits, separate glove visual and collision meshes, and 0.170 kg on each rubber-hand link. That mass is the URDF's hand-link value; it is not a measurement of our physical glove. The meshes depend on the sibling `meshes/` and `mode15_boxing_meshes/` directories.

The historical `boxing` variant fits those visual and collision meshes at the URDF's fixed hand mounts. Each collision mesh has 156 triangles. It retains GigaBrain's mode-15 body and actuator dynamics: compiled joint order, masses, inertias, transforms, joint limits and actuator parameters are checked against the original model. The hand mass is already included in the benchmark's fused wrist body; it is not added a second time.

```bash
uv run --project fighter --extra mjlab python -m fighter.gloves
uv run --project fighter --extra mjlab python -m fighter.demo --robot boxing --backend mjlab
```

The URDF and meshes download into ignored `fighter/models/holoboxing`, with pinned SHA-256 checks. The demo now defaults to `boxing_agile`, which adds official CAD body shells and WBC-AGILE delayed motors; see [geometry and actuators](g1_physics.md). `--robot benchmark` reproduces the earlier ungloved geometry. Experiment records and rollouts identify the model variant; old scores must not be presented as glove results.

GigaBrain also includes a different, older G1 URDF in its asset folder. That file has different hip, ankle and wrist limits. The controller's **benchmark MJCF** is the relevant mode-15 model, so replacing it wholesale from that older URDF would change the experiment. Hardware glove mass, inertia and compliance still need measurement.

The [asset README](https://huggingface.co/datasets/HorizonRobotics/HoloMotion_assets/blob/094fac0cd9f3a69ea8f65372c5ddef9836b4bffb/holoboxing/README.md) says redistribution authorization for the boxing modifications is not established. We link the source here without copying those meshes into this public repository.
