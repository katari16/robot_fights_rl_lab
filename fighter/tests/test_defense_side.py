"""Check the observation-only defense switch without changing action scores."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fighter.planner.defense_side import PURSUIT
from fighter.planner.tactics import Counter


class DefenseTests(unittest.TestCase):
    def policy(self, defense=None):
        a = SimpleNamespace(
            q=torch.zeros(6, 36),
            reserve=torch.zeros(6, 1),
            slip=torch.zeros(6, 2),
            guard=torch.zeros(6, 4),
        )
        rows = torch.tensor([0, 3, 4])
        params = json.loads(PURSUIT.read_text())["params"]
        with patch(
            "fighter.planner.tactics.Frozen",
            return_value=lambda obs: obs.new_zeros(3, 33),
        ):
            policy = Counter(
                SimpleNamespace(a=a), rows, None, [params] * 3, defense=defense
            )
        return policy

    def observations(self):
        obs = torch.zeros(3, 223)
        obs[:, 208] = 0.28
        obs[:, 170] = 0.10
        obs[:, 84] = 1.0
        obs[0, 181] = 1.0
        obs[1, 182] = 1.0
        obs[2, 181:183] = 1.0
        return obs, torch.ones(3, 33, dtype=torch.bool)

    def test_default_parity_and_side_isolation(self):
        baseline, explicit, candidate = (
            self.policy(),
            self.policy({}),
            self.policy({"left_scale": 0.0}),
        )
        obs, mask = self.observations()
        for _ in range(10):
            acts = [p(obs, mask) for p in (baseline, explicit, candidate)]
            torch.testing.assert_close(acts[0], acts[1], rtol=0, atol=0)
            torch.testing.assert_close(acts[0], acts[2], rtol=0, atol=0)
            for field in ("slip", "guard"):
                before = getattr(baseline.a, field)
                torch.testing.assert_close(
                    before, getattr(explicit.a, field), rtol=0, atol=0
                )
                after = getattr(candidate.a, field)
                torch.testing.assert_close(
                    before[[3, 4]], after[[3, 4]], rtol=0, atol=0
                )
                self.assertEqual(after[0].abs().sum(), 0)
                self.assertGreater(before[0].abs().sum(), 0)
                self.assertEqual(after[[1, 2, 5]].abs().sum(), 0)

    def test_delay_and_finite_validation(self):
        delayed = self.policy({"left_start": 0.16})
        obs, mask = self.observations()
        delayed(obs, mask)
        self.assertEqual(delayed.a.guard[0].abs().sum(), 0)
        obs[:, 170] = 0.2
        delayed(obs, mask)
        self.assertGreater(delayed.a.guard[0].abs().sum(), 0)
        for invalid in (
            {"left_scale": np.nan},
            {"left_start": -1},
            {"left_scale": 1.1},
            {"unknown": 0},
        ):
            with self.assertRaises(ValueError):
                self.policy(invalid)


if __name__ == "__main__":
    unittest.main()
