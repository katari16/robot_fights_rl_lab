"""Test episode boundaries, reward isolation and frozen optimizer parameters."""

import unittest
from types import SimpleNamespace
import torch
from learning import advantages, ppo_update, opponent_probabilities
from reward_state import AgentRewardView, reset_punch_state
from evaluation import first_bouts, summarize


class LearningTest(unittest.TestCase):
    def test_original_opponents_keep_their_weight_as_population_grows(self):
        for n in (3, 10, 100):
            weights = opponent_probabilities(n, 0.75, "cpu")
            self.assertAlmostEqual(weights[:2].sum().item(), 0.75)
            self.assertAlmostEqual(weights.sum().item(), 1., places=6)
        self.assertEqual(opponent_probabilities(2, 0.75, "cpu").tolist(), [0.5, 0.5])

    def test_terminal_gae_never_bootstraps_from_reset(self):
        reward = torch.tensor([[2.], [3.]])
        value = torch.tensor([[1.], [1000.]])
        done = torch.tensor([[True], [False]])
        adv, ret = advantages(reward, value, done, torch.tensor([4.]), gamma=0.9)
        self.assertAlmostEqual(ret[0].item(), 2.)
        self.assertAlmostEqual(ret[1].item(), 6.6, places=4)

    def test_reward_state_is_per_agent_and_reset_is_selective(self):
        env = SimpleNamespace(device="cpu")
        a, b = AgentRewardView(env, "A"), AgentRewardView(env, "B")
        a._complete_punch_phase = torch.tensor([[1, 1], [1, 1]])
        self.assertFalse(hasattr(b, "_complete_punch_phase"))
        b._complete_punch_phase = torch.tensor([[2, 2], [2, 2]])
        reset_punch_state(env, torch.tensor([0]))
        self.assertEqual(a._complete_punch_phase.tolist(), [[0, 0], [1, 1]])
        self.assertEqual(b._complete_punch_phase.tolist(), [[0, 0], [2, 2]])

    def test_ppo_updates_actor_without_moving_frozen_decoder(self):
        torch.manual_seed(10)
        actor, critic, decoder = torch.nn.Linear(3, 2), torch.nn.Linear(3, 1), torch.nn.Linear(2, 4)
        decoder.requires_grad_(False)
        std = torch.nn.Parameter(torch.zeros(2))
        optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters(), *decoder.parameters(), std], lr=0.001)
        obs = torch.randn(32, 3)
        with torch.no_grad():
            mean = actor(obs)
            dist = torch.distributions.Normal(mean, std.exp())
            action = dist.sample()
            value = critic(obs).squeeze(-1)
            batch = (obs, obs, action, dist.log_prob(action).sum(-1), value, action[:, 0], torch.ones(32), mean)
            before_actor = actor.weight.clone()
            before_decoder = decoder.weight.clone()
        stats = ppo_update(actor, critic, std, optimizer, batch)
        self.assertTrue(stats)
        self.assertFalse(torch.equal(before_actor, actor.weight))
        self.assertTrue(torch.equal(before_decoder, decoder.weight))

    def test_fast_resets_do_not_inflate_evaluation(self):
        def record(i, outcome):
            return {"env": i, "outcome_A": outcome, "steps": 100,
                    "sums": [[50, 90, 0, 2, 1, 0]]*2,
                    "termination": [{"falldone": outcome == "loss"}, {"falldone": outcome == "win"}]}
        records = [record(0, "loss"), record(0, "win"), record(1, "draw")]
        self.assertEqual(len(first_bouts(records)), 2)
        result = summarize(records, candidate_side=1)
        self.assertEqual(result["win"], 1)
        self.assertEqual(result["score"], 0.75)
        self.assertEqual(result["local_landing_rate"], 0.5)

    def test_entropy_can_be_disabled_during_finetuning(self):
        for coefficient in (0., .005):
            torch.manual_seed(17)
            actor, critic = torch.nn.Linear(3, 2), torch.nn.Linear(3, 1)
            std = torch.nn.Parameter(torch.zeros(2))
            optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters(), std], lr=.001)
            obs = torch.randn(32, 3)
            with torch.no_grad():
                mean = actor(obs)
                dist = torch.distributions.Normal(mean, std.exp())
                action = dist.sample()
                value = critic(obs).squeeze(-1)
                batch = (obs, obs, action, dist.log_prob(action).sum(-1), value,
                         torch.zeros(32), value.clone(), mean)
            ppo_update(actor, critic, std, optimizer, batch, epochs=1, entropy_coef=coefficient)
            if coefficient:
                self.assertTrue((std > 0).all())
            else:
                self.assertTrue(torch.equal(std, torch.zeros_like(std)))


if __name__ == "__main__":
    unittest.main()
