"""Skill memory, reset boundaries and frozen-controller contracts."""

import copy
import unittest
import torch
from options import OptionActor, selector_network, accumulate_macro, update_selector, league_probabilities
from test_metrics import fixture
from metrics import RolloutMetrics
from pathlib import Path
import tempfile
from types import SimpleNamespace
from policies import load_role


class OptionsTest(unittest.TestCase):
    def test_retired_opponents_stop_receiving_new_bouts(self):
        self.assertEqual(league_probabilities(2,'cpu').tolist(),[.5,.5])
        self.assertEqual(league_probabilities(5,'cpu').tolist(),[.375,.375,0.,.125,.125])

    def test_role_loading_preserves_optimizer_parameter_identity(self):
        policy = torch.nn.Module()
        for name in ('prior', 'decoder', 'taskpolicy_ego', 'taskpolicy_opponent', 'critic_ego', 'critic_opponent'):
            setattr(policy, name, torch.nn.Linear(3, 3))
        policy.std_ego = torch.nn.Parameter(torch.zeros(3))
        policy.std_opponent = torch.nn.Parameter(torch.ones(3))
        runner = SimpleNamespace(alg=SimpleNamespace(policy=policy))
        checkpoint = {'model_state_dict': copy.deepcopy(policy.state_dict())}
        for name in ('prior', 'decoder', 'taskpolicy_ego', 'taskpolicy_opponent', 'privileged_ego', 'privileged_opponent'):
            name = name.replace('taskpolicy_', 'taskpolicy_obs_normalizer_').replace('privileged_', 'privileged_obs_normalizer_') if name not in ('prior', 'decoder') else name+'_obs_normalizer'
            norm = torch.nn.Linear(3, 3)
            setattr(runner, name, norm)
            checkpoint[name+'_state_dict'] = copy.deepcopy(norm.state_dict())
        optimizer = torch.optim.Adam(policy.taskpolicy_ego.parameters())
        before = [id(p) for p in policy.taskpolicy_ego.parameters()]
        load_role(runner, checkpoint, 'opponent', 'ego')
        self.assertEqual(before, [id(p) for p in policy.taskpolicy_ego.parameters()])
        self.assertEqual(before, [id(p) for p in optimizer.param_groups[0]['params']])

    def test_terminal_reward_is_included_and_reset_rewards_are_excluded(self):
        total, ended = torch.zeros(2), torch.zeros(2, dtype=torch.bool)
        total, ended = accumulate_macro(total, torch.tensor([10., 2.]), ended, torch.tensor([True, False]), 1.)
        total, ended = accumulate_macro(total, torch.tensor([1000., 3.]), ended, torch.tensor([False, True]), .9)
        self.assertTrue(torch.allclose(total, torch.tensor([10., 4.7])))
        self.assertTrue(ended.all())

    def test_choice_is_held_but_skill_reacts_to_current_state(self):
        expert = torch.nn.Linear(192, 32)
        alternate = copy.deepcopy(expert)
        with torch.no_grad():
            alternate.bias.add_(10)
        selector = selector_network(192, 2)
        with torch.no_grad():
            selector[-1].bias[1] = 1.
        spec = dict(names=['baseline', 'punch'], period=3,
                    expert_states=[expert.state_dict(), alternate.state_dict()], selector_state=selector.state_dict())
        actor = OptionActor(expert, spec)
        obs = torch.zeros(2,192)
        self.assertTrue(torch.allclose(actor(obs), alternate(obs)))
        actor.reset_options(torch.tensor([True, False]))
        changed = torch.ones_like(obs)
        result = actor(changed)
        self.assertTrue(torch.allclose(result[0], expert(changed)[0]))
        self.assertTrue(torch.allclose(result[1], alternate(changed)[1]))
        actor(changed)
        self.assertTrue(torch.allclose(actor(changed), alternate(changed)))
        self.assertFalse(any(p.requires_grad for p in actor.parameters()))

    def test_first_contact_is_one_event_per_hand_per_attempt(self):
        with tempfile.TemporaryDirectory() as folder:
            env = fixture()
            m = RolloutMetrics(env, Path(folder))
            env.scene['robot_A'].data.body_lin_vel_w[:,0,0] = 1.
            env.scene['contact_sensor_robot_B_torso'].data.force_matrix_w[:,0,0,0] = 11.
            m.update(env)
            self.assertEqual(m.latest['first_contacts_by_hand'].tolist(), [[[1.,0.],[0.,0.]]])
            m.update(env)
            self.assertEqual(m.latest['first_contacts_by_hand'].sum().item(), 0)
            env.scene['robot_A'].data.body_lin_vel_w[:,0,0] = -1.
            env.reset_buf[:] = True
            m.update(env)
            self.assertEqual(m.bouts[0]['hand_sums'][0], [[1.,1.],[0.,0.]])
            env.reset_buf[:] = False
            env.scene['robot_A'].data.body_lin_vel_w[:,0,0] = 1.
            m.update(env)
            self.assertEqual(m.latest['first_contacts_by_hand'][0,0,0].item(), 1)

    def test_categorical_ppo_learns_rewarded_choice(self):
        torch.manual_seed(2)
        actor = selector_network(3, 2)
        critic = torch.nn.Linear(5, 1)
        optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=.001)
        obs = torch.randn(256,5)
        with torch.no_grad():
            dist = torch.distributions.Categorical(logits=actor(obs))
            actions = dist.sample()
            values = critic(obs).squeeze(-1)
            batch = (obs, obs, actions, dist.log_prob(actions), values, actions.float(), actions.float())
        stats = update_selector(actor, critic, optimizer, batch)
        self.assertTrue(stats)
        self.assertGreater(torch.softmax(actor(obs),-1)[:,1].mean().item(), .5)


if __name__ == '__main__':
    unittest.main()
