"""Use the arena's mode 15 shells for robot to pad contacts in mjlab."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from fighter import cad, gloves


def spec():
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec

    robot = get_spec()
    # mjlab prefixes asset keys when attaching a spec with in-memory meshes.
    # Register the stock meshes in the same VFS as the added glove and pelvis.
    for mesh in robot.meshes:
        if mesh.file:
            path = Path(robot.modelfiledir) / mesh.compiler.meshdir / mesh.file
            robot.assets[mesh.file] = path.read_bytes()
    for side in ("left", "right"):
        wrist = robot.body(side + "_wrist_yaw_link")
        if not np.allclose(wrist.pos, [0.046, 0, 0]):
            raise ValueError("Unexpected upstream wrist frame")
        wrist.pos = [0.051, 0, 0]
    gloves.fit(robot, 0)
    cad.fit(robot, 0)
    return robot


def config():
    from mjlab.asset_zoo.robots import get_g1_robot_cfg

    cfg = get_g1_robot_cfg()
    (base,) = cfg.collisions
    # Bit 1 retains the original foot/ground and self contacts. Only the
    # CAD surfaces and boxing gloves on bit 2 can see the pad on bit 4.
    masks = {".*_collision_cad": 2, ".*_hand_collision": 3, ".*": 1}
    affinity = {".*_collision_cad": 4, ".*_hand_collision": 5, ".*": 1}
    collisions = replace(
        base,
        geom_names_expr=(".*_collision(_cad)?",),
        contype=masks,
        conaffinity=affinity,
        condim={".*_collision_cad": 3, **base.condim},
    )
    return replace(cfg, spec_fn=spec, collisions=(collisions,))


def install():
    """Configure this training process only, including the world model FK."""
    from supermimic.data import motion_convert
    from supermimic.envs import tracking_env_cfg
    from supermimic.training import loop

    model = spec().compile()
    if (
        tuple(model.joint(i).name for i in range(1, model.njnt))
        != motion_convert.G1_JOINT_NAMES
    ):
        raise ValueError("Unexpected boxing model joint order")

    def load():
        return model

    tracking_env_cfg.get_g1_robot_cfg = config
    motion_convert.load_g1_model = load
    loop.load_g1_model = load
