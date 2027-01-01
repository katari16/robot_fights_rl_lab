"""Check the first contact of each limb against an independent MuJoCo decode."""

import mujoco
import mujoco_warp as mw
import numpy as np
import torch
import warp as wp

from fighter.specialists.impact import TARGETS
from fighter.specialists.train import atomic_json

from . import STORE
from .arena import gpu
from .combat_check import grid
from .repertoire import COMMANDS, NAMES, arena


def force(model, data, side, name):
    parts = {
        "left_hook": ("left_hand",),
        "right_hook": ("right_hand",),
        "left_front_kick": ("left_shin", "left_foot"),
        "left_side_kick": ("left_shin", "left_foot"),
        "right_side_kick": ("right_shin", "right_foot"),
        "right_knee": ("right_shin",),
    }[name]
    net = np.zeros(3)
    peak = 0
    for i, contact in enumerate(data.contact):
        geoms = [model.geom(g).name for g in contact.geom]
        for j in (0, 1):
            if not (
                geoms[j].startswith(tuple(f"g1_{side}/" + p for p in parts))
                and geoms[1 - j].startswith(
                    tuple(f"g1_{1 - side}/" + p for p in TARGETS)
                )
            ):
                continue
            if (
                name == "right_knee"
                and np.linalg.norm(
                    contact.pos - data.body(f"g1_{side}/right_knee_link").xpos
                )
                > 0.11
            ):
                continue
            wrench = np.empty(6)
            mujoco.mj_contactForce(model, data, i, wrench)
            if abs(wrench[0]) > 0.1:
                net += (1 - 2 * j) * (wrench[:3] @ contact.frame.reshape(3, 3))
                peak = max(peak, abs(wrench[0]))
    if peak < 10:
        raise ValueError(f"No matching {name} trigger")
    return net


def compare():
    commands = [16, 17, 18, 19, 20, 23]
    action, side, gaps, seeds = grid(commands, 16)
    a = arena(len(action))
    a.reset(gaps, seeds)
    a.step(50)
    actors = 2 * np.arange(len(action)) + side
    selected = torch.zeros_like(a.tracker.skill)
    selected[actors] = torch.as_tensor(
        [NAMES.index(COMMANDS[i]) for i in action], device="cuda"
    )
    a.tracker.start(a.q, selected, selected != 0)
    data = mujoco.MjData(a.model)
    compared = {}
    for tick in range(90):
        a.controller.replay()
        for _ in range(a.substeps):
            wp.capture_launch(a.physics)
            for actor in a.samples[:, 3].nonzero().flatten().tolist():
                world, seat = divmod(actor, 2)
                if side[world] != seat:
                    raise ValueError("Wrong scoring side")
                name = COMMANDS[action[world]]
                if (name, seat) in compared:
                    continue
                mw.get_data_into(data, a.model, a.d, world_id=world)
                expected = force(a.model, data, seat, name)
                actual = a.samples[actor, :3].cpu().numpy()
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=0.001)
                compared[name, seat] = {
                    "name": name,
                    "seat": seat,
                    "tick": tick,
                    "world": world,
                    "cpu_n": expected.tolist(),
                    "cuda_n": actual.tolist(),
                    "max_error_n": float(abs(expected - actual).max()),
                }
    a.check()
    if set(compared) != {(COMMANDS[i], j) for i in commands for j in (0, 1)}:
        raise ValueError(f"Incomplete limb checks {list(compared)}")
    rows = list(compared.values())
    print(list(compared), max(x["max_error_n"] for x in rows))
    atomic_json(
        STORE / "combat_contacts.json",
        {"motion_sha256": a.repertoire.digest, "contacts": rows},
    )


if __name__ == "__main__":
    with gpu():
        compare()
