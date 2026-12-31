"""Continue the released strategy in physics against immutable opponents.

This is a local PPO league experiment with a frozen controller and a behavior
anchor. It is not the unpublished full LS-NFSP training implementation.
"""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from run import ROOT, SOURCE, RELEASE, RELEASE_SHA256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=8101)
    parser.add_argument("--rollout-steps", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--anchor-weight", type=float, default=0.02)
    parser.add_argument("--entropy-coef", type=float, default=0.005)
    parser.add_argument("--initial-noise-scale", type=float, default=1.0, help="Scale the starting latent standard deviation; deterministic actor remains unchanged")
    parser.add_argument("--filtered-reward", action="store_true", help="Use measured strike events in place of net-force reward matching")
    parser.add_argument("--terminal-bonus", type=float, default=0.0, help="Unscaled win-minus-loss reward at the terminal physics state")
    parser.add_argument("--balance-weight", type=float, help="Enable the preview's torso-upright reward with this weight")
    parser.add_argument("--original-weight", type=float, help="Fixed sampling probability for the two original opponents combined")
    parser.add_argument("--amp-weight", type=float, default=0.0, help="Effective motion-style weight; 0.02 matches preview 0.2 * 0.1 scaling")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--specialist", choices=("left", "right", "defence"), help="Train a named option using bounded, hand-attributed contact events")
    parser.add_argument("--start-role", choices=("ego", "opponent"), help="Defaults to opponent for release, ego for a local candidate")
    parser.add_argument("--checkpoint", type=Path, default=RELEASE)
    parser.add_argument("--output", type=Path, required=True)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not 0 < args.initial_noise_scale <= 1:
        parser.error("--initial-noise-scale must be in (0, 1]")
    if args.entropy_coef < 0:
        parser.error("--entropy-coef must be nonnegative")
    args.headless = True
    args.output = args.output.resolve()
    args.checkpoint = args.checkpoint.resolve()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Use a new run directory: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    if hashlib.sha256(RELEASE.read_bytes()).hexdigest() != RELEASE_SHA256:
        raise ValueError("Released checkpoint changed")
    os.chdir(SOURCE)
    launcher = AppLauncher(args, fast_shutdown=True)
    try:
        import torch
        from learning import advantages, ppo_update, opponent_probabilities
        from metrics import RolloutMetrics
        from policies import load_role
        from runtime import make_environment, make_runner
        from symmetry import Reflection, skill_action

        torch.set_num_threads(8)
        env = make_environment(args.num_envs, args.seed, training=True, filtered_reward=args.filtered_reward,
                               balance_weight=args.balance_weight)
        base = env.unwrapped
        from robot_audit import audit_robot
        (args.output / "robot.json").write_text(json.dumps(audit_robot(base), indent=2) + "\n")
        runner = make_runner(env, args.checkpoint)
        original = torch.load(RELEASE, map_location=env.device, weights_only=True)
        initial = torch.load(args.checkpoint, map_location=env.device, weights_only=True)
        if args.start_role is None:
            args.start_role = "ego" if "local_experiment" in initial else "opponent"
        load_role(runner, initial, args.start_role, "ego")
        reflection = Reflection.from_env(base, "robot_A") if initial.get("mirrored", False) else None
        opponent_reflection = Reflection.from_env(base, "robot_B")
        policy = runner.alg.policy
        policy.requires_grad_(False)
        actor, critic, log_std = policy.taskpolicy_ego, policy.critic_ego, policy.std_ego
        if policy.noise_std_type != "log":
            raise ValueError("This learner expects the released log-standard-deviation policy")
        with torch.no_grad():
            log_std.add_(torch.log(torch.tensor(args.initial_noise_scale, device=env.device)))
        actor.requires_grad_(True)
        critic.requires_grad_(True)
        log_std.requires_grad_(True)
        anchor = copy.deepcopy(actor).requires_grad_(False)
        optimizer = runner.alg.optimizer_ego
        optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
        if not all(id(p) in optimized for p in [*actor.parameters(), *critic.parameters(), log_std]):
            raise RuntimeError("Optimizer is detached from the active actor, critic or noise parameters")
        optimizer.load_state_dict(initial[f"optimizer_{args.start_role}_state_dict"])
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate
        pool = []
        for role in ("ego", "opponent"):
            network = copy.deepcopy(actor).requires_grad_(False)
            network.mirrored = False
            prefix = f"taskpolicy_{role}."
            network.load_state_dict({k.removeprefix(prefix): v for k, v in original["model_state_dict"].items() if k.startswith(prefix)})
            norm = copy.deepcopy(runner.taskpolicy_obs_normalizer_ego)
            norm.load_state_dict(original[f"taskpolicy_obs_normalizer_{role}_state_dict"])
            norm.eval()
            pool.append((f"release_{role}", network, norm))
        def sample_opponents(count):
            if args.original_weight is None:
                return torch.randint(len(pool), (count,), device=env.device)
            if count == 0:
                return torch.empty(0, dtype=torch.long, device=env.device)
            return torch.multinomial(opponent_probabilities(len(pool), args.original_weight, env.device), count, replacement=True)
        opponent_ids = sample_opponents(args.num_envs)
        style = None
        if args.amp_weight:
            from style import MotionStyle
            style = MotionStyle(base, SOURCE / "source/whole_body_tracking/whole_body_tracking/motions/boxing_20251226",
                                initial.get("local_amp_state_dict"), reflection=reflection)
            print(f"Local AMP enabled: {len(style.sources)} clips, {len(style.demo)} pairs, effective weight {args.amp_weight}", flush=True)
        metrics = RolloutMetrics(base, args.output)
        original_rewards = base._get_rewards
        def measured_rewards():
            result = original_rewards()
            metrics.update(base)
            if args.filtered_reward:
                hits = metrics.latest["landed_attempts"]
                difference = hits[:, 0] - hits[:, 1]
                result["robot_A"] += difference
                result["robot_B"] -= difference
            if args.terminal_bonus:
                a = base.extras["robot_A"]["dones"]["falldone"].float()
                b = base.extras["robot_B"]["dones"]["falldone"].float()
                result["robot_A"] += args.terminal_bonus * (b-a)
                result["robot_B"] += args.terminal_bonus * (a-b)
            if args.specialist:
                # Credit the first measured contact immediately, once per
                # attempt. Extra force and sustained pushing earn no more.
                events = metrics.latest["first_contacts_by_hand"]
                if args.specialist == "defence":
                    result["robot_A"] -= 3 * events[:, 1].sum(-1)
                else:
                    hand = ("left", "right").index(args.specialist)
                    result["robot_A"] += 3 * events[:, 0, hand]
                    misses = metrics.latest["completed_by_hand"] - metrics.latest["landed_by_hand"]
                    result["robot_A"] -= .1 * misses[:, 0, hand]
            if style is not None:
                result["robot_A"] = 0.8 * result["robot_A"] + args.amp_weight * style.reward_before_reset()
            return result
        base._get_rewards = measured_rewards
        _, extras = env.get_observations()
        manifest = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        manifest.update(method="PPO with frozen motor hierarchy, original/past opponents and behavior anchor; no AMP or NFSP claim",
                        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(), release_sha256=RELEASE_SHA256,
                        reward_correction="punch buffers isolated by robot and cleared at bout reset")
        manifest["mirrored"] = reflection is not None
        if args.specialist:
            manifest["specialist_objective"] = "Additional +3 first contact for selected hand (defence: -3 received); -0.1 selected-hand missed attempt. No force bonus. Other native/filter/terminal/style terms retained."
        import importlib.metadata
        manifest["versions"] = {p: importlib.metadata.version(p) for p in ("isaacsim", "isaaclab", "torch", "rsl-rl-lib")}
        manifest["source_commit"] = "52f54137770ff632391dd091e973ceb098ba3f98"
        manifest["code_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}
        manifest["restart_semantics"] = "weights and Adam state continue; episodes, behavior anchor and opponent history start afresh"
        if style is not None:
            manifest["method"] = "PPO league with reconstructed AMP, frozen motor hierarchy and behavior anchor; no NFSP claim"
            manifest["motion_reference_hashes"] = style.sources
            manifest["motion_reference_pairs"] = len(style.demo)
            manifest["restart_semantics"] += "; AMP network and Adam continue, negative replay restarts"
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

        def inputs(extras, agent, role):
            obs = extras["observations"][agent]
            if reflection is not None and agent == "robot_A":
                obs = reflection.observation(obs)
            return (getattr(runner, f"taskpolicy_obs_normalizer_{role}")(obs["task_policy"]),
                    getattr(runner, f"privileged_obs_normalizer_{role}")(obs["critic"]),
                    runner.prior_obs_normalizer(obs["prior"].reshape(args.num_envs, -1)),
                    runner.decoder_obs_normalizer(obs["decoder"]))

        def save(iteration):
            checkpoint = copy.deepcopy(initial)
            checkpoint["model_state_dict"] = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
            checkpoint["optimizer_ego_state_dict"] = optimizer.state_dict()
            checkpoint["iter"] = int(initial["iter"]) + iteration
            # Retain exact statistics for the moved role and untouched decoder.
            for name in ("taskpolicy_obs_normalizer_ego", "taskpolicy_obs_normalizer_opponent", "privileged_obs_normalizer_ego", "privileged_obs_normalizer_opponent", "prior_obs_normalizer", "decoder_obs_normalizer"):
                checkpoint[name + "_state_dict"] = getattr(runner, name).state_dict()
            # The released average actor is not an average of this new run.
            checkpoint.pop("avg_model_state_dict", None)
            checkpoint.pop("avg_model_state_dict_opponent", None)
            checkpoint["local_experiment"] = {"iteration": iteration, "manifest": manifest,
                                              "pool": [p[0] for p in pool], "seed": args.seed}
            if style is not None:
                checkpoint["local_amp_state_dict"] = style.state_dict()
            else:
                checkpoint.pop("local_amp_state_dict", None)
            target = args.output / f"candidate_{iteration:05d}.pt"
            temporary = target.with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(target)
            return target

        save(0)
        start = time.monotonic()
        for iteration in range(1, args.iterations + 1):
            rows = []
            for _ in range(args.rollout_steps):
                with torch.no_grad():
                    obs, cobs, prior_obs, decoder_obs = inputs(extras, "robot_A", "ego")
                    mean = actor(obs)
                    dist = torch.distributions.Normal(mean, log_std.exp())
                    latent = dist.sample()
                    value = critic(cobs).squeeze(-1)
                    logp = dist.log_prob(latent).sum(-1)
                    prior, _ = policy.act_inference_prior(prior_obs)
                    action = policy.decoder(torch.cat((decoder_obs, torch.nn.functional.normalize(latent + prior, dim=-1)), dim=-1))
                    if reflection is not None:
                        action = reflection.action(action)
                    ob = extras["observations"]["robot_B"]
                    z_opponent = torch.zeros_like(latent)
                    overrides = []
                    for j, (_, network, norm) in enumerate(pool):
                        mask = opponent_ids == j
                        if mask.any():
                            if getattr(network, "mirrored", False):
                                ids = mask.nonzero().flatten()
                                overrides.append((mask, skill_action(runner, network, norm,
                                                   {k: v[mask] for k, v in ob.items()}, opponent_reflection, ids)))
                            else:
                                z_opponent[mask] = network(norm(ob["task_policy"][mask]))
                    op_prior, _ = policy.act_inference_prior(runner.prior_obs_normalizer(ob["prior"].reshape(args.num_envs, -1)))
                    op_action = policy.decoder(torch.cat((runner.decoder_obs_normalizer(ob["decoder"]), torch.nn.functional.normalize(z_opponent + op_prior, dim=-1)), dim=-1))
                    for mask, value in overrides:
                        op_action[mask] = value
                    _, rewards, done, next_extras = env.step({"robot_A": action, "robot_B": op_action})
                    if style is not None:
                        style.after_step(done)
                    rows.append((obs, cobs, latent, logp, value, rewards["robot_A"].clone(), done.clone(), anchor(obs)))
                    # Keep opponent identity for the whole bout; original actors
                    # remain in the pool after every historical snapshot.
                    opponent_ids[done] = sample_opponents(int(done.sum()))
                    extras = next_extras
            with torch.no_grad():
                last_value = critic(inputs(extras, "robot_A", "ego")[1]).squeeze(-1)
                columns = [torch.stack([row[i] for row in rows]) for i in range(8)]
                adv, ret = advantages(columns[5], columns[4], columns[6], last_value)
                flatten = lambda x: x.flatten(0, 1)
                batch = tuple(flatten(x) for x in (columns[0], columns[1], columns[2], columns[3], columns[4], adv, ret, columns[7]))
            stats = ppo_update(actor, critic, log_std, optimizer, batch, anchor_weight=args.anchor_weight,
                               entropy_coef=args.entropy_coef)
            style_stats = style.update() if style is not None else None
            record = {"iteration": iteration, "samples": iteration * args.num_envs * args.rollout_steps,
                      "elapsed_s": time.monotonic() - start, "mean_reward": columns[5].mean().item(),
                      "bouts": len(metrics.bouts), "pool_size": len(pool), "updates": len(stats),
                      "latent_std_mean": log_std.detach().exp().mean().item(),
                      "anchor_mean_rms": columns[7].square().mean().sqrt().item(),
                      "loss": {k: sum(s[k] for s in stats) / len(stats) for k in stats[0]} if stats else {}}
            if style_stats is not None:
                record["motion_discriminator"] = style_stats
            with (args.output / "progress.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            if iteration % 10 == 0:
                print(json.dumps(record), flush=True)
            if iteration % args.save_every == 0 or iteration == args.iterations:
                target = save(iteration)
                pool.append((target.name, copy.deepcopy(actor).requires_grad_(False), copy.deepcopy(runner.taskpolicy_obs_normalizer_ego)))
                (args.output / f"metrics_{iteration:05d}.json").write_text(json.dumps(metrics.report(), indent=2) + "\n")
        # Assert the frozen controller and original artifact survived training.
        for prefix in ("decoder.", "prior."):
            for key, value in initial["model_state_dict"].items():
                if key.startswith(prefix) and not torch.equal(value, policy.state_dict()[key]):
                    raise AssertionError(f"Frozen component changed: {key}")
        if hashlib.sha256(RELEASE.read_bytes()).hexdigest() != RELEASE_SHA256:
            raise AssertionError("Original checkpoint changed")
        (args.output / "complete.json").write_text(json.dumps({"iterations": args.iterations, "samples": args.iterations * args.num_envs * args.rollout_steps, "elapsed_s": time.monotonic() - start, "frozen_controller_unchanged": True}, indent=2) + "\n")
        print("Training complete; candidates require separate evaluation.", flush=True)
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
