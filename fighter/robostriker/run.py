"""Run the released RoboStriker policies in their articulated Isaac Lab environment.

This entry point records a reproduction baseline before changing the learner.
Run with this directory's isolated Python environment; see docs/robostriker.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "external/RoboStriker-Preview"
RELEASE = SOURCE / "logs/rsl_marl/g1_flat_rsl_rl_ppo_stage3/combat/model_3000.pt"
RELEASE_SHA256 = "9f8bb366cdb3fd9d2752d7f7aed67a7391d9ca58aadf361f0f569b35ed54f8bc"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=7101)
    parser.add_argument("--output", type=Path, default=ROOT / "fighter/output/robostriker/baseline")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--collision-view", action="store_true", help="Render the imported collision shapes")
    parser.add_argument("--checkpoint", type=Path, default=RELEASE)
    parser.add_argument("--policy", choices=("best_response", "average"), default="best_response")
    parser.add_argument("--ego-role", choices=("ego", "opponent"), default="ego")
    parser.add_argument("--opponent-role", choices=("ego", "opponent"), default="opponent")
    parser.add_argument("--opponent-policy", choices=("best_response", "average"))
    parser.add_argument("--opponent-checkpoint", type=Path)
    parser.add_argument("--swap-sides", action="store_true")
    parser.add_argument("--fixed-skill", help="For an option checkpoint, inspect one embedded skill instead of using the selector")
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    args.enable_cameras = args.video
    args.output = args.output.resolve()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Use a new evaluation directory: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    args.checkpoint = args.checkpoint.resolve()
    if args.opponent_checkpoint is not None:
        args.opponent_checkpoint = args.opponent_checkpoint.resolve()
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if args.checkpoint == RELEASE and digest != RELEASE_SHA256:
        raise ValueError("Released checkpoint hash mismatch")
    os.chdir(SOURCE)
    launcher = AppLauncher(args, fast_shutdown=True)
    app = launcher.app
    try:
        import torch
        from runtime import make_environment, make_runner
        env = make_environment(args.num_envs, args.seed, args.video)
        base = env.unwrapped
        from robot_audit import audit_robot, show_collision_geometry
        (args.output / "robot.json").write_text(json.dumps(audit_robot(base), indent=2) + "\n")
        update_collision_view = show_collision_geometry(base) if args.collision_view else None
        runner = make_runner(env, args.checkpoint)
        from policies import load_role, reset_options
        checkpoint = torch.load(args.checkpoint, weights_only=True, map_location=base.device)
        opponent_checkpoint_path = args.opponent_checkpoint or args.checkpoint
        opponent_checkpoint = torch.load(opponent_checkpoint_path, weights_only=True, map_location=base.device)
        load_role(runner, checkpoint, args.ego_role, "opponent" if args.swap_sides else "ego", args.policy)
        load_role(runner, opponent_checkpoint, args.opponent_role, "ego" if args.swap_sides else "opponent", args.opponent_policy or args.policy)
        if args.fixed_skill:
            actor = getattr(runner.alg.policy, "taskpolicy_opponent" if args.swap_sides else "taskpolicy_ego")
            if not hasattr(actor, "names") or args.fixed_skill not in actor.names:
                raise ValueError("--fixed-skill must name a skill embedded in the option checkpoint")
            actor.forced_choice = actor.names.index(args.fixed_skill)
        from symmetry import inference_policy
        policy = inference_policy(runner, base)
        obs, extras = env.get_observations()
        report = {
            "checkpoint_sha256": digest, "policy": args.policy, "source_commit": "52f54137770ff632391dd091e973ceb098ba3f98",
            "seed": args.seed, "num_envs": args.num_envs, "steps_requested": args.steps,
            "ego_role": args.ego_role, "opponent_role": args.opponent_role, "swap_sides": args.swap_sides,
            "fixed_skill": args.fixed_skill,
            "collision_view": args.collision_view,
            "opponent_policy": args.opponent_policy or args.policy,
            "opponent_checkpoint_sha256": hashlib.sha256(Path(opponent_checkpoint_path).read_bytes()).hexdigest(),
            "physics_dt": base.physics_dt, "control_dt": base.step_dt,
            "comparison": "local candidate rollout; not paper benchmark parity" if "local_experiment" in checkpoint else "released policy reproduction; not paper benchmark parity",
        }
        import importlib.metadata
        report["versions"] = {p: importlib.metadata.version(p) for p in ("isaacsim", "isaaclab", "torch", "rsl-rl-lib")}
        report["joint_names"] = base.scene["robot_A"].joint_names
        (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        from metrics import RolloutMetrics
        metrics = RolloutMetrics(base, args.output)
        original_rewards = base._get_rewards
        def measured_rewards():
            result = original_rewards()
            metrics.update(base)
            return result
        base._get_rewards = measured_rewards
        total_rewards = torch.zeros((2, args.num_envs), device=base.device)
        resets = 0
        trace = []
        writer = None
        camera_target = None
        if args.video:
            import imageio.v2 as imageio
            writer = imageio.get_writer(str(args.output / "rollout.mp4"), fps=50, codec="libx264", quality=8)
        start = time.monotonic()
        try:
            with torch.inference_mode():
                for step in range(args.steps):
                    actions = policy(extras)
                    if not all(torch.isfinite(a).all() for a in actions.values()):
                        raise FloatingPointError("Policy produced nonfinite actions")
                    obs, rewards, dones, extras = env.step(actions)
                    for role in ("ego", "opponent"):
                        reset_options(getattr(runner.alg.policy, f"taskpolicy_{role}"), dones)
                    resets += int(dones.sum())
                    for i, agent in enumerate(("robot_A", "robot_B")):
                        total_rewards[i] += rewards[agent]
                    if step % 5 == 0:
                        trace.append({"step": step, "roots": [base.scene[a].data.root_pos_w[0].tolist() for a in ("robot_A", "robot_B")],
                                      "skills": {role: actor.names[int(actor.choices[0])]
                                                 for role in ("ego", "opponent")
                                                 if hasattr(actor := getattr(runner.alg.policy, f"taskpolicy_{role}"), "choices")}})
                    if writer is not None:
                        if update_collision_view:
                            update_collision_view()
                        import numpy as np
                        midpoint = sum(base.scene[a].data.root_pos_w[0] for a in ("robot_A", "robot_B")).cpu().numpy() / 2
                        midpoint[2] = 0.85
                        # Follow translation without rotating with the fighters.
                        camera_target = midpoint if camera_target is None or bool(dones[0]) else 0.94 * camera_target + 0.06 * midpoint
                        base.sim.set_camera_view(camera_target + np.array([2.6, -3.2, 1.5]), camera_target)
                        frame = base.render()
                        actor = getattr(runner.alg.policy, "taskpolicy_opponent" if args.swap_sides else "taskpolicy_ego")
                        if hasattr(actor, "choices"):
                            from PIL import Image, ImageDraw, ImageFont
                            frame = Image.fromarray(frame)
                            draw = ImageDraw.Draw(frame)
                            font = ImageFont.load_default(size=24)
                            label = f"Skill: {actor.names[int(actor.choices[0])]}   |   {(step+1)*base.step_dt:.1f} s"
                            draw.rectangle((18,18,560,60), fill=(20,28,35))
                            draw.text((30,25), label, font=font, fill='white')
                            frame = np.asarray(frame)
                        writer.append_data(frame)
                    if (step + 1) % 250 == 0:
                        print(json.dumps({"step": step + 1, "resets": resets, "elapsed_s": round(time.monotonic() - start, 2)}), flush=True)
        finally:
            if writer:
                writer.close()
        report.update(completed_steps=args.steps, resets=resets, elapsed_s=time.monotonic() - start, mean_returns=total_rewards.mean(dim=1).tolist(), metrics=metrics.report())
        report["skill_choices"] = {role: dict(zip(actor.names, actor.counts.tolist()))
                                  for role in ("ego", "opponent")
                                  if hasattr(actor := getattr(runner.alg.policy, f"taskpolicy_{role}"), "counts")}
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        (args.output / "trace.json").write_text(json.dumps(trace) + "\n")
        print(json.dumps(report), flush=True)
        env.close()
    except BaseException:
        # Kit's fast shutdown exits the process, so print failures before close.
        import traceback
        import sys
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        # Native Kit teardown can hang after an initialization failure.
        # Preserve a nonzero process status instead of Kit's fast exit(0).
        os._exit(1)
    finally:
        app.close()


if __name__ == "__main__":
    main()
