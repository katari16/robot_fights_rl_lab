"""Check skill transitions and real robot-to-robot contact before training."""

import argparse
import json
from pathlib import Path
import numpy as np
from fighter.world import World


def validate(output, transitions=True, robot_model="benchmark", backend="mujoco"):
    output.mkdir(parents=True, exist_ok=True)
    world = World(robot_model=robot_model, backend=backend)
    names = [n for n in world.clips if n != "hold"]
    if not names:
        raise ValueError("Qualify skills first")
    report = {
        "robot_model": robot_model,
        "physics_backend": backend,
        "transitions": [],
        "contacts": [],
        "hardware_validated": False,
    }
    if transitions:
        for first in names:
            for second in names:
                world.reset()
                upright = True
                for skill in [first, second]:
                    before = world.data.qpos.copy()
                    caches = [
                        {k: v.copy() for k, v in c.cache.items()}
                        for c in world.controllers
                    ]
                    for i in range(2):
                        if not world.command(i, skill):
                            upright = False
                            break
                    assert np.array_equal(before, world.data.qpos), (
                        "Skill request changed physical state"
                    )
                    for c, cache in zip(world.controllers, caches):
                        assert all(
                            np.array_equal(c.cache[k], v) for k, v in cache.items()
                        ), "Skill change reset tracker memory"
                    for _ in range(len(world.clips[skill]["joint_pos"])):
                        world.step()
                        upright &= all(world.upright(i) for i in range(2))
                report["transitions"].append(
                    {"from": first, "to": second, "upright_both": bool(upright)}
                )
        print(
            "Transitions",
            sum(r["upright_both"] for r in report["transitions"]),
            "/",
            len(report["transitions"]),
            flush=True,
        )
    for skill in [n for n in names if "punch" in n or "kick" in n]:
        for separation in [0.55, 0.65, 0.75]:
            world.reset(separation)
            world.command(0, skill)
            poses = []
            upright = np.ones(2, dtype=bool)
            for _ in range(len(world.clips[skill]["joint_pos"]) + 50):
                world.step()
                poses.append(world.data.qpos.copy())
                upright &= [world.upright(i) for i in range(2)]
            row = {
                "skill": skill,
                "separation_m": separation,
                "score": world.score.tolist(),
                "upright": upright.tolist(),
                "events": world.events,
                "peak_contact_force_n": world.peak_contact_force,
            }
            report["contacts"].append(row)
            assert world.score[0] <= 1 and world.score[1] == 0, (
                "Scoring is not bounded per strike"
            )
            np.savez_compressed(
                output / f"{skill}-{separation:.2f}m.npz",
                qpos=poses,
                fps=[50],
                robot_model=world.robot_model,
            )
            print(json.dumps(row), flush=True)
    (output / "interaction.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "output/interaction"
    )
    parser.add_argument("--skip-transitions", action="store_true")
    parser.add_argument(
        "--robot",
        choices=["benchmark", "boxing", "boxing_cad", "boxing_agile"],
        default="benchmark",
    )
    parser.add_argument("--backend", choices=["mujoco", "mjlab"], default="mujoco")
    args = parser.parse_args()
    validate(args.output, not args.skip_transitions, args.robot, args.backend)
