"""Train a masked skill selector against fixed and historical opponents."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/robot-fights-mpl")

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.monitor import Monitor
from fighter.env import SkillFightEnv, SkillDecisionEnv, FixedSkillOpponent
from fighter.world import World
from fighter.checkpoint import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--steps-per-round", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--anchors", nargs="*", type=Path, default=[])
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--entropy", type=float, default=0.015)
    parser.add_argument(
        "--robot",
        choices=["benchmark", "boxing", "boxing_cad", "boxing_agile"],
        default="boxing",
    )
    parser.add_argument(
        "--decision-events",
        action="store_true",
        help="Collect only decisions at which another skill can begin",
    )
    parser.add_argument("--gamma", type=float)
    parser.add_argument(
        "--active-opponents",
        action="store_true",
        help="Replace standing practice with active random opponents",
    )
    parser.add_argument(
        "--fixed-skill-opponents",
        action="store_true",
        help="Include frozen left-punch, right-punch and right-kick opponents",
    )
    parser.add_argument("--backend", choices=("mjlab", "mujoco"), default="mjlab")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.rounds < 1 or args.steps_per_round < 1:
        parser.error("Training counts must be positive")
    if args.output.exists():
        parser.error("Use a new output directory")
    raw = (SkillDecisionEnv if args.decision_events else SkillFightEnv)(
        world=World(robot_model=args.robot, backend=args.backend, device=args.device),
        opponent_weights=(0.0, 0.5, 0.5) if args.active_opponents else (0.2, 0.3, 0.5),
    )
    if not {"left_punch", "right_punch", "right_kick"}.issubset(raw.names):
        parser.error("Qualify the punch and kick skills before training the fighter")
    qualification = (
        Path(__file__).parent
        / "skills"
        / (
            f"{args.robot}-mjlab-qualification.json"
            if args.backend == "mjlab"
            else (
                "boxing-qualification.json"
                if args.robot == "boxing"
                else "qualification.json"
            )
        )
    )
    qualified = json.loads(qualification.read_text())
    for name in raw.names:
        if name == "hold":
            continue
        digest = hashlib.sha256(
            (Path(__file__).parent / "skills" / f"{name}.npz").read_bytes()
        ).hexdigest()
        if qualified.get("admitted", {}).get(name, {}).get("sha256") != digest:
            parser.error(f"{name} has not passed qualification on {args.robot}")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True)
    env = Monitor(raw, str(args.output / "episodes.csv"))
    config = dict(
        n_steps=args.rollout_steps,
        batch_size=64,
        n_epochs=args.epochs,
        gamma=args.gamma
        if args.gamma is not None
        else (1.0 if args.decision_events else 0.995),
        gae_lambda=args.gae_lambda,
        learning_rate=args.learning_rate,
        ent_coef=args.entropy,
    )
    parent_samples = None
    if args.resume:
        previous = verify(args.resume, raw.names)
        if previous.get("checkpoint_kind") == "inference_export":
            parser.error(
                "PuffeRL exports contain inference weights only; resume the native PuffeRL checkpoint instead"
            )
        policy = MaskablePPO.load(
            args.resume, env=env, device="cpu", seed=args.seed, **config
        )
    else:
        policy = MaskablePPO(
            "MlpPolicy",
            env,
            **config,
            policy_kwargs={"net_arch": [128, 128]},
            device="cpu",
            seed=args.seed,
            verbose=1,
        )
    if args.resume:
        parent_samples = {
            "count": policy.num_timesteps,
            "unit": previous.get("sample_unit", "5hz_ticks"),
        }
        unit = "skill_decisions" if args.decision_events else "5hz_ticks"
        if unit != parent_samples["unit"]:
            policy.num_timesteps = 0
        # Do not mix the parent run's episode statistics or sample units.
        policy.ep_info_buffer = None
        policy.ep_success_buffer = None
    for anchor in args.anchors:
        verify(anchor, raw.names)
        raw.pool.append(MaskablePPO.load(anchor, device="cpu"))
    fixed_skills = (
        ["left_punch", "right_punch", "right_kick"]
        if args.fixed_skill_opponents
        else []
    )
    raw.pool.extend(FixedSkillOpponent(raw.names, n) for n in fixed_skills)
    policy.save(args.output / "initial.zip")
    manifest = {
        "parent_samples": parent_samples,
        "sample_unit": "skill_decisions" if args.decision_events else "5hz_ticks",
        "qualification_sha256": hashlib.sha256(qualification.read_bytes()).hexdigest(),
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob("*.py")
        },
        "robot_model": args.robot,
        "physics_backend": args.backend,
        "physics_device": args.device,
        "config": config,
        "resume": str(args.resume) if args.resume else None,
        "anchors": [str(p) for p in args.anchors],
        "match_clock": "terminal",
        "seed": args.seed,
        "actions": raw.names,
        "rounds": args.rounds,
        "steps_per_round": args.steps_per_round,
        "decision_dt": 0.2,
        "initial_separation_m": raw.separation,
        "episode_seconds": raw.episode_steps * 0.2,
        "controller": "frozen GigaBrain-WBC-0.5",
        "opponent_mixture": dict(
            zip(["hold", "random", "population"], raw.opponent_weights.tolist())
        ),
        "fixed_skill_opponents": fixed_skills,
        "snapshots": [],
        "training_started": time.time(),
        "skills_sha256": {
            n: hashlib.sha256(
                (Path(__file__).parent / "skills" / f"{n}.npz").read_bytes()
            ).hexdigest()
            for n in raw.names
            if n != "hold"
        },
    }
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    start = time.monotonic()
    initial_timesteps = policy.num_timesteps
    (args.output / "train-source.py").write_text(Path(__file__).read_text())
    for iteration in range(args.rounds):
        policy.learn(args.steps_per_round, reset_num_timesteps=False)
        path = args.output / f"round_{iteration:02d}.zip"
        policy.save(path)
        # Frozen snapshots enter the pool only after a training round. Current
        # opponent objects remain unchanged until the next episode reset.
        snapshot = MaskablePPO.load(path, device="cpu")
        raw.pool.append(snapshot)
        manifest["snapshots"].append(path.name)
        manifest["timesteps"] = policy.num_timesteps
        manifest["new_timesteps"] = policy.num_timesteps - initial_timesteps
        manifest["physical_control_ticks"] = raw.physics_ticks_total
        manifest["elapsed_seconds"] = time.monotonic() - start
        (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    env.close()


if __name__ == "__main__":
    main()
