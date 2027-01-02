"""Compare live Warp contact samples against MuJoCo's CPU wrench decoder."""

import mujoco
import mujoco_warp as mw
import numpy as np
import torch
import warp as wp

from fighter.specialists.impact import Strike
from fighter.specialists.train import atomic_json

from . import CLIPS, STORE
from .arena import Arena, gpu


def check():
    arena = Arena(6)
    arena.reset(np.full(6, 0.56), np.arange(6) + 90873)
    arena.step(50)
    actors = np.arange(6) * 2 + np.arange(6) % 2
    scheduled = np.zeros(12, np.int64)
    scheduled[actors] = np.repeat([2, 3, 4], 2)
    if not arena.command(torch.as_tensor(scheduled, device="cuda")).all():
        raise ValueError("Invalid stance")
    data = mujoco.MjData(arena.model)
    compared = {}
    for frame in range(165):
        arena.controller.replay()
        for _ in range(arena.substeps):
            wp.capture_launch(arena.physics)
            triggered = arena.samples[:, 3].nonzero().flatten().tolist()
            for row in triggered:
                if row in compared:
                    continue
                world, side = divmod(row, 2)
                if row != actors[world]:
                    raise AssertionError("Wrong scoring side")
                mw.get_data_into(data, arena.model, arena.d, world_id=world)
                contacts = []
                for i, contact in enumerate(data.contact):
                    wrench = np.empty(6)
                    mujoco.mj_contactForce(arena.model, data, i, wrench)
                    if abs(wrench[0]) > 0.1:
                        contacts.append(
                            {
                                "geoms": [
                                    arena.model.geom(g).name for g in contact.geom
                                ],
                                "force_on_second_n": wrench[:3]
                                @ contact.frame.reshape(3, 3),
                            }
                        )
                skill = CLIPS[scheduled[row]]
                strike = Strike(skill, 0)
                dt = arena.model.opt.timestep
                strike.observe(side, data.time, dt, contacts, data.qpos, True)
                force = strike.impulse / dt
                actual = arena.samples[row, :3].cpu().numpy()
                np.testing.assert_allclose(actual, force, rtol=2e-5, atol=1e-3)
                if not strike.seconds:
                    raise AssertionError("GPU awarded a point without a legal contact")
                compared[row] = {
                    "world": world,
                    "side": side,
                    "motion": skill,
                    "frame": frame,
                    "cpu_n": force.tolist(),
                    "cuda_n": actual.tolist(),
                    "max_error_n": float(np.max(np.abs(actual - force))),
                }
            if len(compared) == 6:
                arena.check()
                return {"hz": 500, "first_contact": list(compared.values())}
    raise AssertionError(f"Missing contacts for {set(actors) - set(compared)}")


if __name__ == "__main__":
    with gpu():
        report = check()
        print(report, flush=True)
        atomic_json(STORE / "contact_check.json", report)
