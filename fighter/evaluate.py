"""Evaluate frozen selectors against fixed opponents on paired starting sides."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.utils import set_random_seed
from fighter.env import SkillFightEnv
from fighter.world import World
from fighter.checkpoint import verify


def evaluate(
    checkpoints,
    output,
    seeds,
    seconds=30.0,
    record=None,
    opponents=("hold", "random", "scripted"),
    robot_model=None,
):
    torch.set_num_threads(2)
    source_models = {
        json.loads((p.parent / "run.json").read_text()).get("robot_model", "benchmark")
        for p in checkpoints
    }
    if len(source_models) > 1 and robot_model is None:
        raise ValueError("Set --robot explicitly for cross-model transfer evaluation")
    robot_model = robot_model or next(iter(source_models))
    env = SkillFightEnv(episode_seconds=seconds, world=World(robot_model=robot_model))
    report = {
        "robot_model": robot_model,
        "source_robot_models": sorted(source_models),
        "seeds": seeds,
        "seconds": seconds,
        "actions": env.names,
        "matches": [],
        "summary": {},
    }
    snapshots = {
        str(path): MaskablePPO.load(path, device="cpu") for path in checkpoints
    }
    for path in checkpoints:
        verify(path, env.names)
    for label, policy in snapshots.items():
        rivals = list(opponents) + [n for n in snapshots if n != label]
        report["summary"][label] = {}
        for rival in rivals:
            results = []
            env.opponent_mode = (
                rival if rival in ("hold", "random", "scripted") else "snapshot"
            )
            env.pool = [] if env.opponent_mode != "snapshot" else [snapshots[rival]]
            for seed in seeds:
                for side in (0, 1):
                    set_random_seed(seed)
                    obs, _ = env.reset(seed=seed, options={"side": side})
                    total = 0.0
                    choices = {n: 0 for n in env.names}
                    capture = bool(
                        record
                        and seed == seeds[0]
                        and side == 0
                        and rival == "scripted"
                    )
                    env.recording = [] if capture else None
                    for _ in range(env.episode_steps):
                        action, _ = policy.predict(
                            obs, action_masks=env.action_masks(), deterministic=True
                        )
                        if env.world.ready(side):
                            choices[env.names[int(action)]] += 1
                        obs, reward, terminated, truncated, info = env.step(int(action))
                        total += reward
                        if terminated or truncated:
                            break
                    match = {
                        "policy": label,
                        "rival": rival,
                        "seed": seed,
                        "side": side,
                        "return": total,
                        "choices": choices,
                        "duration_s": env.world.steps * 0.02,
                        **info,
                    }
                    results.append(match)
                    report["matches"].append(match)
                    if capture:
                        record.mkdir(parents=True, exist_ok=True)
                        poses, scores, active = zip(*env.recording)
                        np.savez_compressed(
                            record / f"{Path(label).stem}-scripted.npz",
                            qpos=poses,
                            score=scores,
                            active=active,
                            fps=[50],
                            robot_model=robot_model,
                            label=f"{Path(label).stem} against held-out scripted opponent",
                            outcome=info["outcome"],
                        )
            outcomes = np.array([r["outcome"] for r in results])
            report["summary"][label][rival] = {
                "wins": int((outcomes > 0).sum()),
                "draws": int((outcomes == 0).sum()),
                "losses": int((outcomes < 0).sum()),
                "mean_return": float(np.mean([r["return"] for r in results])),
                "mean_points_for": float(
                    np.mean([r["score"][r["side"]] for r in results])
                ),
                "mean_points_against": float(
                    np.mean([r["score"][1 - r["side"]] for r in results])
                ),
                "own_falls": sum(int(r["falls"][r["side"]]) for r in results),
                "opponent_falls": sum(int(r["falls"][1 - r["side"]]) for r in results),
                "choices": {
                    n: sum(r["choices"][n] for r in results) for n in env.names
                },
            }
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2) + "\n")
            print(Path(label).name, rival, report["summary"][label][rival], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1001, 1002, 1003])
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--record", type=Path)
    parser.add_argument(
        "--opponents",
        nargs="*",
        choices=["hold", "random", "scripted"],
        default=["hold", "random", "scripted"],
    )
    parser.add_argument(
        "--robot",
        choices=["benchmark", "boxing"],
        help="Explicit transfer evaluation on another model",
    )
    args = parser.parse_args()
    evaluate(
        args.checkpoints,
        args.output,
        args.seeds,
        args.seconds,
        args.record,
        args.opponents,
        args.robot,
    )
