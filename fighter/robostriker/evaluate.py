"""Paired cross-play, using the first complete bout from each environment."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from run import SOURCE, RELEASE, RELEASE_SHA256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7101, 7102, 7103])
    parser.add_argument("--opponents", nargs="+", choices=("ego", "opponent"), default=["ego", "opponent"])
    parser.add_argument("--sides", nargs="+", type=int, choices=(0, 1), default=[0, 1])
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch", action="store_true", help="Run all matchups together; num-envs is per matchup")
    parser.add_argument("--output", type=Path, required=True)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    args.output = args.output.resolve()
    args.checkpoints = [p.resolve() for p in args.checkpoints]
    if len(set((p.parent.name, p.name) for p in args.checkpoints)) != len(args.checkpoints):
        raise ValueError("Run/checkpoint names must be distinct within a comparison")
    if hashlib.sha256(RELEASE.read_bytes()).hexdigest() != RELEASE_SHA256:
        raise ValueError("Original checkpoint changed")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Use a new evaluation directory: {args.output}")
    for checkpoint in args.checkpoints:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(SOURCE)
    launcher = AppLauncher(args, fast_shutdown=True)
    try:
        import torch
        if args.batch:
            from batch_evaluation import run_batch
            run_batch(args)
            return
        from evaluation import first_bouts, summarize
        from metrics import RolloutMetrics
        from policies import load_role, reset_options
        from runtime import make_environment, make_runner
        torch.set_num_threads(8)
        env = make_environment(args.num_envs, args.seeds[0])
        base = env.unwrapped
        runner = make_runner(env, RELEASE)
        original = torch.load(RELEASE, weights_only=True, map_location=env.device)
        original_rewards = base._get_rewards
        results = []
        for path in args.checkpoints:
            checkpoint = torch.load(path, weights_only=True, map_location=env.device)
            for opponent in args.opponents:
                for seed in args.seeds:
                    for side in args.sides:
                        name = f"{path.parent.name}-{path.stem}-{opponent}-{seed}-side{side}"
                        folder = args.output / name
                        folder.mkdir()
                        load_role(runner, checkpoint, "ego", "opponent" if side else "ego")
                        load_role(runner, original, opponent, "ego" if side else "opponent")
                        base._get_rewards = original_rewards
                        base.reset(seed=seed)
                        _, extras = env.get_observations()
                        metrics = RolloutMetrics(base, folder)
                        def measured_rewards():
                            result = original_rewards()
                            metrics.update(base)
                            return result
                        base._get_rewards = measured_rewards
                        from symmetry import inference_policy
                        policy = inference_policy(runner, base)
                        start = time.monotonic()
                        with torch.no_grad():
                            for _ in range(args.steps):
                                actions = policy(extras)
                                if not all(torch.isfinite(a).all() for a in actions.values()):
                                    raise FloatingPointError("Nonfinite evaluation actions")
                                _, _, done, extras = env.step(actions)
                                for role in ("ego", "opponent"):
                                    reset_options(getattr(runner.alg.policy, f"taskpolicy_{role}"), done)
                        records = first_bouts(metrics.bouts)
                        report = {"checkpoint": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                  "opponent": opponent, "opponent_sha256": RELEASE_SHA256,
                                  "seed": seed, "candidate_side": side, "num_envs": args.num_envs,
                                  "steps": args.steps, "elapsed_s": time.monotonic()-start,
                                  "protocol": "deterministic actors; release fall/timeout rules; one first bout per environment",
                                  "paper_parity": False, "censored": args.num_envs-len(records),
                                  "result": summarize(records, side)}
                        (folder / "first_bouts.json").write_text(json.dumps(records) + "\n")
                        (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
                        results.append(report)
                        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
                        print(json.dumps(report), flush=True)
                        if report["censored"]:
                            raise RuntimeError("Not every first bout finished; extend the evaluation horizon")
        (args.output / "complete.json").write_text(json.dumps({"comparisons": len(results), "bouts": sum(r["result"]["bouts"] for r in results)}, indent=2) + "\n")
        env.close()
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
