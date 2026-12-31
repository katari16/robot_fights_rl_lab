# General Motion Retargeting (vendored)

This directory is a vendored copy of [YanjieZe/GMR](https://github.com/YanjieZe/GMR)
(MIT, see `LICENSE`) and keeps the upstream repository layout:

```text
deploy/teleop/gmr/
  LICENSE
  general_motion_retargeting/     # upstream library package
    motion_retarget.py            # GeneralMotionRetargeting
    params.py                     # robot / IK-config registries
    ik_configs/                   # human-to-robot mappings
```

## Local additions

The package stays API-compatible with upstream
(`GeneralMotionRetargeting(src_human=..., tgt_robot=...)`) and adds only what
the PICO (`xrobot`) to Maker L01 path needs:

- `maker_l01` entries in `params.py` for both `xrobot` and `smpl` input.
- Config-gated solver features: joint posture regularization, fixed solver
  iterations with warmup, independent root horizontal scaling, and velocity
  limits derived from joint types. Configs that do not set these keys keep the
  upstream behaviour (`unitree_g1` does).
- `robot_xml` / `ik_config_path` keyword overrides for callers that keep their
  own robot resources.

Robot descriptions stay with their deployment adapters:

- `deploy/unitree_g1/assets/retargeting/g1_mocap_29dof.xml`
- `deploy/maker_l01/assets/maker_l01/xml/maker_l01.xml`

`deploy.teleop.gmr` re-exports the solver for the G1 runtime, and the Maker L01
controller loads the same package by path, so both robots share one solver
implementation.
