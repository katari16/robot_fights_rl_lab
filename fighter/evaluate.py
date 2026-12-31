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


def summarize(results, names):
    outcomes = np.array([r["outcome"] for r in results])
    return {
        "wins": int((outcomes > 0).sum()),
        "draws": int((outcomes == 0).sum()),
        "losses": int((outcomes < 0).sum()),
        "mean_return": float(np.mean([r["return"] for r in results])),
        "mean_points_for": float(np.mean([r["score"][r["side"]] for r in results])),
        "mean_points_against": float(
            np.mean([r["score"][1 - r["side"]] for r in results])
        ),
        "own_falls": sum(int(r["falls"][r["side"]]) for r in results),
        "opponent_falls": sum(int(r["falls"][1 - r["side"]]) for r in results),
        "choices": {n: sum(r["choices"][n] for r in results) for n in names},
    }


def evaluate(
    checkpoints,
    output,
    seeds,
    seconds=30.0,
    record=None,
    opponents=("hold", "random", "scripted"),
    robot_model=None,
    stochastic=False,
    workers=1,
    backend=None,
    device="cuda:0",
):
    if not seeds or workers < 1:
        raise ValueError("Seeds and worker count must be nonempty/positive")
    if workers > 1 and len(seeds) > 1:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing

        workers = min(workers, len(seeds))
        parts = output.parent / (output.stem + "-parts")
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = [
                pool.submit(
                    evaluate,
                    checkpoints,
                    parts / f"{i}.json",
                    seeds[i::workers],
                    seconds,
                    record if i == 0 else None,
                    opponents,
                    robot_model,
                    stochastic,
                    1,
                    backend,
                    device,
                )
                for i in range(workers)
            ]
            reports = [f.result() for f in futures]
        result = reports[0]
        result["seeds"] = seeds
        result["workers"] = workers
        result["matches"] = [m for r in reports for m in r["matches"]]
        result["matches"].sort(
            key=lambda m: (m["policy"], m["rival"], seeds.index(m["seed"]), m["side"])
        )
        for label, rivals in result["summary"].items():
            for rival in rivals:
                rows = [
                    m
                    for m in result["matches"]
                    if m["policy"] == label and m["rival"] == rival
                ]
                rivals[rival] = summarize(rows, result["actions"])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
        print("Combined", output, flush=True)
        return result
    torch.set_num_threads(2)
    source_models = {
        json.loads((p.parent / "run.json").read_text()).get("robot_model", "benchmark")
        for p in checkpoints
    }
    if len(source_models) > 1 and robot_model is None:
        raise ValueError("Set --robot explicitly for cross-model transfer evaluation")
    robot_model = robot_model or next(iter(source_models))
    source_backends = {
        json.loads((p.parent / "run.json").read_text()).get("physics_backend", "mujoco")
        for p in checkpoints
    }
    if backend is None and len(source_backends) > 1:
        raise ValueError("Set --backend explicitly for cross-backend evaluation")
    backend = backend or next(iter(source_backends))
    env = SkillFightEnv(
        episode_seconds=seconds,
        world=World(robot_model=robot_model, backend=backend, device=device),
    )
    env.snapshot_deterministic = not stochastic
    report = {
        "decision_mode": "sampled" if stochastic else "most_likely",
        "physics_backend": backend,
        "source_physics_backends": sorted(source_backends),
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
                            obs,
                            action_masks=env.action_masks(),
                            deterministic=not stochastic,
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
                            record
                            / f"{Path(label).parent.name + '-' if len(snapshots) > 1 else ''}{Path(label).stem}{'-sampled' if stochastic else ''}-scripted.npz",
                            qpos=poses,
                            score=scores,
                            active=active,
                            fps=[50],
                            robot_model=robot_model,
                            backend=backend,
                            label=f"{Path(label).stem} / {report['decision_mode']} / cyclic opponent",
                            decision_mode=report["decision_mode"],
                            outcome=info["outcome"],
                        )
            report["summary"][label][rival] = summarize(results, env.names)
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
        choices=["benchmark", "boxing", "boxing_cad", "boxing_agile"],
        help="Explicit transfer evaluation on another model",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample the learned strategy rather than taking its most likely skill",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--backend", choices=("mjlab", "mujoco"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    evaluate(
        args.checkpoints,
        args.output,
        args.seeds,
        args.seconds,
        args.record,
        args.opponents,
        args.robot,
        args.stochastic,
        args.workers,
        args.backend,
        args.device,
    )
