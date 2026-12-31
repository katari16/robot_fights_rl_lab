"""Evaluate several strategies in disjoint blocks of one physics scene."""

import copy
import hashlib
import itertools
import json
import time

import torch

from evaluation import first_bouts, summarize
from metrics import RolloutMetrics
from policies import load_role, reset_options
from robot_audit import audit_robot
from run import RELEASE, RELEASE_SHA256
from runtime import make_environment, make_runner


def run_batch(args):
    torch.set_num_threads(8)
    cases = list(itertools.product(args.checkpoints, args.opponents, args.seeds, args.sides))
    width = args.num_envs
    n = len(cases) * width
    env = make_environment(n, args.seeds[0])
    base = env.unwrapped
    (args.output / "robot.json").write_text(json.dumps(audit_robot(base), indent=2) + "\n")
    runner = make_runner(env, RELEASE)
    checkpoints = {p: torch.load(p, weights_only=True, map_location=env.device) for p in set(args.checkpoints + [RELEASE])}
    banks = {}
    assignments = [{}, {}]
    for i, (path, opponent, seed, side) in enumerate(cases):
        for physical_side, key in ((side, (path, "ego")), (1-side, (RELEASE, opponent))):
            # Stateful option selectors need separate memories on each side.
            key = (*key, physical_side)
            if key not in banks:
                load_role(runner, checkpoints[key[0]], key[1], "ego")
                banks[key] = (copy.deepcopy(runner.alg.policy.taskpolicy_ego).requires_grad_(False),
                              copy.deepcopy(runner.taskpolicy_obs_normalizer_ego))
            assignments[physical_side].setdefault(key, []).extend(range(i*width, (i+1)*width))
    assignments = [{key: torch.tensor(ids, device=env.device) for key, ids in side.items()} for side in assignments]

    # Match the sampled material, COM and default-angle perturbations across
    # candidates for each seed. The source startup randomization runs once.
    reference = {}
    for i, (_, _, seed, _) in enumerate(cases):
        reference.setdefault(seed, i)
    for name in ("robot_A", "robot_B"):
        robot = base.scene[name]
        material = robot.root_physx_view.get_material_properties()
        coms = robot.root_physx_view.get_coms()
        default_pos = robot.data.default_joint_pos
        for i, (_, _, seed, _) in enumerate(cases):
            a, b = slice(i*width, (i+1)*width), slice(reference[seed]*width, (reference[seed]+1)*width)
            material[a] = material[b].clone()
            coms[a] = coms[b].clone()
            default_pos[a] = default_pos[b].clone()
        indices = torch.arange(n, device="cpu")
        robot.root_physx_view.set_material_properties(material, indices)
        robot.root_physx_view.set_coms(coms, indices)
    # Reset each block with its own seed. Native observation noise and interval
    # disturbances continue independently; trajectories are not bitwise paired.
    for i, (_, _, seed, _) in enumerate(cases):
        base.seed(seed)
        base._reset_idx(torch.arange(i*width, (i+1)*width, device=env.device))
    base.scene.write_data_to_sim()
    base.sim.forward()
    base.scene.update(base.physics_dt)
    _, extras = env.get_observations()
    metrics = RolloutMetrics(base, args.output)
    native_rewards = base._get_rewards
    def measured_rewards():
        result = native_rewards()
        metrics.update(base)
        return result
    base._get_rewards = measured_rewards
    start = time.monotonic()
    controller = runner.alg.policy
    from symmetry import Reflection, skill_action
    reflections = [Reflection.from_env(base, agent) for agent in ("robot_A", "robot_B")]
    with torch.inference_mode():
        for step in range(args.steps):
            actions = {}
            for side, agent in enumerate(("robot_A", "robot_B")):
                obs = extras["observations"][agent]
                latent = torch.zeros((n, 32), device=env.device)
                overrides = []
                for key, ids in assignments[side].items():
                    network, normalizer = banks[key]
                    reflected = getattr(network, "mirrored", False) or any(getattr(x, "mirrored", False) for x in getattr(network, "experts", []))
                    if reflected:
                        overrides.append((ids, skill_action(runner, network, normalizer,
                                          {k: v[ids] for k, v in obs.items()}, reflections[side], ids)))
                    else:
                        latent[ids] = network(normalizer(obs["task_policy"][ids]))
                prior, _ = controller.act_inference_prior(runner.prior_obs_normalizer(obs["prior"].reshape(n, -1)))
                actions[agent] = controller.decoder(torch.cat((runner.decoder_obs_normalizer(obs["decoder"]),
                                                               torch.nn.functional.normalize(latent+prior, dim=-1)), dim=-1))
                for ids, action in overrides:
                    actions[agent][ids] = action
            if not all(torch.isfinite(a).all() for a in actions.values()):
                raise FloatingPointError("Nonfinite batch-evaluation action")
            _, _, done, extras = env.step(actions)
            for side in assignments:
                for key, ids in side.items():
                    reset_options(banks[key][0], done[ids])
            if (step+1) % 250 == 0:
                print(json.dumps({"step": step+1, "matchups": len(cases), "environments": n,
                                  "elapsed_s": time.monotonic()-start}), flush=True)
    records = first_bouts(metrics.bouts)
    results = []
    for i, (path, opponent, seed, side) in enumerate(cases):
        selected = [dict(r, env=r["env"]-i*width) for r in records if i*width <= r["env"] < (i+1)*width]
        folder = args.output / f"{path.parent.name}-{path.stem}-{opponent}-{seed}-side{side}"
        folder.mkdir()
        report = {"checkpoint": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "opponent": opponent, "opponent_sha256": RELEASE_SHA256,
                  "seed": seed, "candidate_side": side, "num_envs": width, "steps": args.steps,
                  "protocol": "deterministic actors; release fall/timeout rules; one first bout per environment",
                  "batch_protocol": "matched initial poses/materials/COM within seed; independent observation noise and pushes",
                  "paper_parity": False, "censored": width-len(selected), "result": summarize(selected, side)}
        (folder / "first_bouts.json").write_text(json.dumps(selected) + "\n")
        (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        results.append(report)
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    if any(r["censored"] for r in results):
        raise RuntimeError("Not every first bout completed; extend the horizon")
    (args.output / "complete.json").write_text(json.dumps({"matchups": len(cases), "bouts": len(records),
                                                           "elapsed_s": time.monotonic()-start}, indent=2) + "\n")
    print(json.dumps({"results": [{"checkpoint": r["checkpoint"], "opponent": r["opponent"], "seed": r["seed"], "side": r["candidate_side"], **r["result"]} for r in results]}), flush=True)
    env.close()
