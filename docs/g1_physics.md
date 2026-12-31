# G1 geometry and actuators

We use the **Unitree G1 mode 15**, GigaBrain's released tracking controller, and WBC-AGILE's delayed DC motor formulation. `boxing_agile` is the combined simulation profile. This is an adaptation for our controller and robot revision; it is not an AGILE checkpoint or a calibration measured on our hardware.

![Previous contact proxies, corrected CAD shells and robot surfaces](assets/g1-mode15-collision-comparison.jpg)

## Geometry

The source is Unitree's [mode 15 URDF](https://github.com/unitreerobotics/unitree_ros/blob/de7f712acbe0b9dde77ca4e1c35183396c2a9b82/robots/g1_description/g1_29dof_mode_15.urdf), pinned to `de7f712a`. The downloader checks the original Git blob digest for the URDF, license and every mesh. Joint frames, axes and limits are checked against GigaBrain before assembly. Masses, inertias, armature and joint order remain the checkpoint's values.

The previous model used tracking capsules and spheres for opponent contact. The new model builds 32 convex shells per robot from the official CAD, including the pelvis, waist and shoulder housings. HoloBoxing supplies the [glove geometry](boxing_g1.md). Opponent contact includes tangential friction.

The official URDF is not itself a complete fighting collider specification: it omits pelvis/waist collisions and uses four small ground-contact spheres per foot. We derive the outer shells from its visual CAD. Supporting planes enclose the original vertices; sampled directional excess is limited to 5 mm. Convexification fills concavities. The [mesh audit](results/fighter/mode15-cad-audit.json) records the source, size and approximation error; its directional sample is not a full surface-distance bound.

GigaBrain's explicit self-contact proxies and foot-ground support contacts remain in use. Other body-ground impacts, opponent contact and ring contact use CAD shells. This preserves the controller's support model while correcting the surfaces that meet the other robot. Glove compliance, foot friction and self-contact fidelity still need physical measurements.

## Actuators

[WBC-AGILE's FAQ](https://github.com/nvidia-isaac/WBC-AGILE/blob/862d135a1b292ecc4161f9fc103561105e99f25d/OFFICE_HOUR_FAQ.md) reports real-robot testing of both its delayed motor and implicit actuator setups. It also says full system identification has not been completed. We use its [delayed DC motor implementation](https://github.com/nvidia-isaac/WBC-AGILE/blob/862d135a1b292ecc4161f9fc103561105e99f25d/agile/rl_env/mdp/actuators/actuators.py), pinned at `862d135a`, with the four-quadrant envelope inherited from [Isaac Lab DCMotor](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/actuators/actuator_pd.py).

| Parameter | This integration |
| --- | --- |
| Torque computation | Explicit PD at 200 Hz, before every physical step |
| Policy rate | GigaBrain at 50 Hz |
| Target delay | 0–4 physics steps, sampled per robot and actuator group at reset; arms have zero delay |
| Torque envelope | AGILE/Isaac Lab four-quadrant DC motor curve, including overspeed braking |
| Saturation parameters | AGILE: legs 180, ankles 80, waist 120, arms 40 Nm; these describe the curve, not permitted output torques |
| Actual effort cap | Minimum of the mode 15 joint cap and the released controller cap |
| Speed parameters | Mode 15 URDF values, not the older G1 limits in AGILE's original asset |
| Gains and armature | Released GigaBrain values retained; wrist pitch/yaw remain capped at 5 Nm |

The original implicit position actuator is disabled in this profile, so PD is applied once. Delay affects targets, not measured joint feedback. The first target fills the reset buffer, avoiding an artificial zero-pose command. Unit tests cover delay timing, reset, braking and torque limits. Joint limits do not establish impact safety, motor temperature or continuous-duty capability.

All four skills passed the clean and two 40 N disturbance trials. All [16 consecutive skill transitions](results/fighter/mode15-agile-transitions.json) stayed upright in mjlab. These are limited simulation checks, not hardware validation.

## Reproduce

```bash
uv sync --project fighter --extra mjlab --locked
uv run --project fighter --extra mjlab python -m fighter.download
uv run --project fighter --extra mjlab python -m fighter.gloves
uv run --project fighter --extra mjlab python -m fighter.cad
uv run --project fighter --extra mjlab python -m fighter.demo --robot boxing_agile --separation 0.55
uv run --project fighter --extra mjlab python -m fighter.qualify \
  --robot boxing_agile --backend mjlab --recheck-library \
  --output fighter/output/agile-qualification
uv run --project fighter --extra mjlab python -m fighter.contact_check \
  --robot boxing_agile --separation 0.55 \
  --output fighter/output/agile-contacts
```

`boxing` retains the historical model. `boxing_cad` isolates the geometry change with the old actuator; `boxing_agile` adds the delayed motor. New boxing profiles score glove or foot/shin hits on head, torso armor and pelvis. Historical profiles retain their torso/pelvis rule. Compare learning checkpoints within the same profile and seed set, rather than treating changed geometry or scoring as a learning improvement.

The upper policy still selects stationary skills. It does not yet solve approach locomotion, and 0.65 m is outside the punches' measured reach with the corrected geometry. Physical deployment requires checking the mode, loaded joint order, gains, measured latency and sustained motor limits on the actual robot.
