"""Train a discrete fighter above a frozen bank of reactive motor skills."""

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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--skills', nargs='+', type=Path, default=[])
    p.add_argument('--names', nargs='+')
    p.add_argument('--num-envs', type=int, default=2048)
    p.add_argument('--iterations', type=int, default=150)
    p.add_argument('--rollout-steps', type=int, default=16, help='Selector decisions per rollout')
    p.add_argument('--period', type=int, default=10, help='50 Hz control ticks per decision')
    p.add_argument('--learning-rate', type=float, default=3e-4)
    p.add_argument('--entropy-coef', type=float, default=.01)
    p.add_argument('--seed', type=int, default=13001)
    p.add_argument('--save-every', type=int, default=25)
    p.add_argument('--resume', type=Path)
    p.add_argument('--output', type=Path, required=True)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.skills and (not args.names or len(args.skills) != len(args.names) or len(args.skills) < 2 or len(set(args.names)) != len(args.names)):
        p.error('Provide at least two distinct names, one per skill')
    if not args.skills and not args.resume:
        p.error('Provide --skills and --names, or a self-contained --resume checkpoint')
    if min(args.period, args.rollout_steps, args.iterations, args.num_envs) < 1:
        p.error('Training dimensions must be positive')
    args.headless = True
    args.output = args.output.resolve()
    args.skills = [x.resolve() for x in args.skills]
    if args.resume:
        args.resume = args.resume.resolve()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Use a new output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    if hashlib.sha256(RELEASE.read_bytes()).hexdigest() != RELEASE_SHA256:
        raise ValueError('Released checkpoint changed')
    os.chdir(SOURCE)
    launcher = AppLauncher(args, fast_shutdown=True)
    try:
        import torch
        from torch import nn
        from learning import advantages, opponent_probabilities
        from metrics import RolloutMetrics
        from options import (OptionActor, selector_network, choose_latent, with_previous,
                             update_selector, accumulate_macro, league_probabilities)
        from policies import load_role, reset_options
        from runtime import make_environment, make_runner
        from robot_audit import audit_robot
        from symmetry import Reflection, bank_action, skill_action

        torch.set_num_threads(8)
        env = make_environment(args.num_envs, args.seed, training=True, filtered_reward=True)
        base = env.unwrapped
        (args.output / 'robot.json').write_text(json.dumps(audit_robot(base), indent=2)+'\n')
        runner = make_runner(env, RELEASE)
        controller = runner.alg.policy
        original = torch.load(RELEASE, map_location=env.device, weights_only=True)
        saved = torch.load(args.resume, map_location=env.device, weights_only=True) if args.resume else None
        if args.skills:
            checkpoints = [torch.load(x, map_location=env.device, weights_only=True) for x in args.skills]
            bank_hashes = [hashlib.sha256(x.read_bytes()).hexdigest() for x in args.skills]
        else:
            args.names = saved['option_policy']['names']
            bank_hashes = saved['option_policy']['source_hashes']
            checkpoints = []
            for state, mirrored in zip(saved['option_policy']['expert_states'], saved['option_policy'].get('expert_mirrors', [False]*len(args.names))):
                checkpoint = copy.deepcopy(saved)
                checkpoint.pop('option_policy')
                checkpoint['mirrored'] = mirrored
                for key, value in state.items():
                    checkpoint['model_state_dict']['taskpolicy_ego.'+key] = value
                checkpoints.append(checkpoint)
        initial = checkpoints[0]
        experts = []
        for checkpoint in checkpoints:
            if 'option_policy' in checkpoint:
                raise ValueError('Skill bank must contain flat reactive skills')
            load_role(runner, checkpoint, 'ego', 'ego')
            experts.append(copy.deepcopy(controller.taskpolicy_ego).requires_grad_(False))
            for field in ('taskpolicy_obs_normalizer_ego_state_dict', 'privileged_obs_normalizer_ego_state_dict'):
                if any(not torch.equal(v, initial[field][k]) for k, v in checkpoint[field].items()):
                    raise ValueError('All skills must use identical observation normalization')
        load_role(runner, initial, 'ego', 'ego')
        controller.requires_grad_(False)
        k, n = len(experts), args.num_envs
        selector = selector_network(192, k).to(env.device)
        critic = nn.Sequential(nn.Linear(225+k, 256), nn.ELU(), nn.Linear(256,128), nn.ELU(), nn.Linear(128,1)).to(env.device)
        optimizer = torch.optim.Adam([*selector.parameters(), *critic.parameters()], lr=args.learning_rate)
        if args.resume:
            if saved['option_policy']['source_hashes'] != bank_hashes or saved['option_policy']['period'] != args.period:
                raise ValueError('Resume requires the same frozen skills and decision period')
            selector.load_state_dict(saved['option_policy']['selector_state'])
            critic.load_state_dict(saved['option_critic'])
            optimizer.load_state_dict(saved['option_optimizer'])
            for group in optimizer.param_groups:
                group['lr'] = args.learning_rate
        initial_frozen = [copy.deepcopy(expert.state_dict()) for expert in experts]
        pool = []
        for role in ('ego', 'opponent'):
            load_role(runner, original, role, 'opponent')
            pool.append((f'release_{role}', copy.deepcopy(controller.taskpolicy_opponent).requires_grad_(False),
                         copy.deepcopy(runner.taskpolicy_obs_normalizer_opponent)))
        def sample_opponents(count):
            weights = league_probabilities(len(pool), env.device)
            return torch.multinomial(weights, count, replacement=True) if count else torch.empty(0, dtype=torch.long, device=env.device)
        opponents = sample_opponents(n)
        previous = torch.zeros(n, device=env.device, dtype=torch.long)
        reflections = {agent:Reflection.from_env(base,agent) for agent in ('robot_A','robot_B')}
        metrics = RolloutMetrics(base, args.output)
        native_rewards = base._get_rewards
        def reward():
            result = native_rewards()
            metrics.update(base)
            events = metrics.latest['first_contacts_by_hand'].sum(-1)
            fa = base.extras['robot_A']['dones']['falldone'].float()
            fb = base.extras['robot_B']['dones']['falldone'].float()
            # Bounded contact events and bout outcome. No bonus for force,
            # requested actions, distance alone or moving the opponent's body.
            result['robot_A'] = events[:,0]-events[:,1] + 10*(fb-fa)
            result['robot_A'] += .1*base.step_dt*(metrics.latest['upright'][:,0]-1)
            return result
        base._get_rewards = reward
        _, extras = env.get_observations()
        manifest = {key: [str(x) for x in value] if key == 'skills' else str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()}
        manifest.update(method='Categorical PPO over frozen reactive skills; fixed original and frozen historical opponents',
                        skill_hashes=bank_hashes, release_sha256=RELEASE_SHA256,
                        normalization='Shared, frozen source-role B statistics; actor 192 plus previous-skill one-hot; critic 225 plus one-hot',
                        reward='One per first filtered contact per attempt; -1 received; +10 opponent fall, -10 own fall; .1 per second orientation penalty',
                        reset_semantics='Terminal reward included; subsequent ticks in that interval use baseline and are excluded from return. Global decision cadence is retained.',
                        restart_semantics='Selector, critic and Adam resume; physical episodes, RNG and opponent history restart',
                        code_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')})
        (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        def specification():
            return dict(names=args.names, period=args.period, source_hashes=bank_hashes,
                        expert_mirrors=[getattr(x,'mirrored',False) for x in experts],
                        expert_states=[{k:v.cpu().clone() for k,v in x.state_dict().items()} for x in experts],
                        selector_state={k:v.cpu().clone() for k,v in selector.state_dict().items()})
        def save(iteration):
            result = copy.deepcopy(initial)
            result.pop('avg_model_state_dict', None)
            result.pop('avg_model_state_dict_opponent', None)
            result.pop('local_amp_state_dict', None)
            result['option_policy'] = specification()
            result['option_critic'] = critic.state_dict()
            result['option_optimizer'] = optimizer.state_dict()
            result['local_experiment'] = dict(iteration=iteration, manifest=manifest, seed=args.seed)
            path = args.output / f'candidate_{iteration:05d}.pt'
            temporary = path.with_suffix('.tmp')
            torch.save(result, temporary)
            temporary.replace(path)
            return path
        save(0)
        start = time.monotonic()
        gamma = .999
        selection_counts = torch.zeros(k, device=env.device)
        def inputs(extras, agent='robot_A'):
            ob = extras['observations'][agent]
            return runner.taskpolicy_obs_normalizer_ego(ob['task_policy']), runner.privileged_obs_normalizer_ego(ob['critic'])
        def decode(ob, latent):
            prior, _ = controller.act_inference_prior(runner.prior_obs_normalizer(ob['prior'].reshape(n,-1)))
            return controller.decoder(torch.cat((runner.decoder_obs_normalizer(ob['decoder']), torch.nn.functional.normalize(latent+prior, dim=-1)), -1))
        for iteration in range(1, args.iterations+1):
            rows = []
            for _ in range(args.rollout_steps):
                with torch.no_grad():
                    obs, cobs = inputs(extras)
                    sobs, scobs = with_previous(obs, previous, k), with_previous(cobs, previous, k)
                    distribution = torch.distributions.Categorical(logits=selector(sobs))
                    choices = distribution.sample()
                    actions = choices.clone()
                    logp = distribution.log_prob(choices)
                    value = critic(scobs).squeeze(-1)
                    selection_counts += torch.bincount(choices, minlength=k)
                    total = torch.zeros(n, device=env.device)
                    ended = torch.zeros(n, device=env.device, dtype=torch.bool)
                    for tick in range(args.period):
                        ob = extras['observations']['robot_A']
                        own_action = bank_action(runner,experts,choices,runner.taskpolicy_obs_normalizer_ego,ob,reflections['robot_A'])
                        other = extras['observations']['robot_B']
                        op_latent = torch.zeros((n,32),device=env.device)
                        overrides = []
                        for j, (_, network, norm) in enumerate(pool):
                            # Run full batches so option memory stays attached
                            # to environments even as opponents get resampled.
                            mask = opponents == j
                            if not mask.any():
                                continue
                            reflected = getattr(network,'mirrored',False) or any(getattr(x,'mirrored',False) for x in getattr(network,'experts',[]))
                            if reflected:
                                values = skill_action(runner,network,norm,other,reflections['robot_B'])
                                overrides.append((mask,values))
                            else:
                                values = network(norm(other['task_policy']))
                                op_latent[mask] = values[mask]
                        op_action = decode(other,op_latent)
                        for mask,values in overrides:
                            op_action[mask] = values[mask]
                        _, rewards, done, extras = env.step({'robot_A': own_action, 'robot_B': op_action})
                        total, ended = accumulate_macro(total, rewards['robot_A'], ended, done, gamma**tick)
                        choices[done] = 0
                        opponents[done] = sample_opponents(int(done.sum()))
                        for _, network, _ in pool:
                            reset_options(network, done)
                    previous = choices
                    rows.append((sobs, scobs, actions, logp, value, total, ended))
            with torch.no_grad():
                _, cobs = inputs(extras)
                last_value = critic(with_previous(cobs, previous, k)).squeeze(-1)
                cols = [torch.stack([row[i] for row in rows]) for i in range(7)]
                adv, ret = advantages(cols[5], cols[4], cols[6], last_value, gamma=gamma**args.period, lam=.95)
                batch = tuple(x.flatten(0,1) for x in (*cols[:5], adv, ret))
            stats = update_selector(selector, critic, optimizer, batch, entropy_coef=args.entropy_coef)
            record = dict(iteration=iteration, decisions=iteration*n*args.rollout_steps,
                          control_steps=iteration*n*args.rollout_steps*args.period,
                          elapsed_s=time.monotonic()-start, bouts=len(metrics.bouts),
                          mean_reward=cols[5].mean().item(), choices=dict(zip(args.names, selection_counts.tolist())),
                          pool=[x[0] for x in pool],
                          losses={key: sum(x[key] for x in stats)/len(stats) for key in stats[0]} if stats else {})
            with (args.output/'progress.jsonl').open('a') as f:
                f.write(json.dumps(record)+'\n')
            if iteration % 5 == 0:
                print(json.dumps(record), flush=True)
            if iteration % args.save_every == 0 or iteration == args.iterations:
                target = save(iteration)
                network = OptionActor(experts[0], specification()).to(env.device)
                pool.append((target.name, network, copy.deepcopy(runner.taskpolicy_obs_normalizer_ego)))
                (args.output/f'metrics_{iteration:05d}.json').write_text(json.dumps(metrics.report(), indent=2)+'\n')
        for expert, frozen in zip(experts, initial_frozen):
            if any(not torch.equal(v, frozen[key]) for key,v in expert.state_dict().items()):
                raise AssertionError('Frozen skill changed')
        for prefix in ('decoder.', 'prior.'):
            if any(not torch.equal(v, controller.state_dict()[key]) for key,v in original['model_state_dict'].items() if key.startswith(prefix)):
                raise AssertionError('Frozen motor controller changed')
        if hashlib.sha256(RELEASE.read_bytes()).hexdigest() != RELEASE_SHA256:
            raise AssertionError('Original checkpoint changed')
        (args.output/'complete.json').write_text(json.dumps(dict(iterations=args.iterations,
            decisions=args.iterations*n*args.rollout_steps, control_steps=args.iterations*n*args.rollout_steps*args.period,
            elapsed_s=time.monotonic()-start, frozen_skills_and_controller_unchanged=True), indent=2)+'\n')
        print('Selector training complete; separate evaluation is required.', flush=True)
        env.close()
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        launcher.app.close()


if __name__ == '__main__':
    main()
