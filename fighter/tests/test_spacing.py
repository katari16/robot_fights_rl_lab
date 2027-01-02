"""State transitions, legal actions, and physical evidence for scripted footwork."""

import unittest

import numpy as np
import torch

from fighter.planner.spacing import Footwork, enable_retreat
from fighter.planner.spacing_review import measure


def situation(n):
    obs = torch.zeros(n, 223)
    obs[:, 83] = 1
    obs[:, 206] = obs[:, 208] = 0.26
    obs[:, 204] = 0.4
    obs[:, 221] = 1
    mask = torch.zeros(n, 33, dtype=torch.bool)
    mask[:, [0, 1, 23]] = True
    return obs, mask


class SpacingTest(unittest.TestCase):
    def test_mask_isolation(self):
        obs, mask = situation(5)
        obs[1, 83] = 0
        obs[2, 204] = 0.14
        allowed = torch.ones(33, dtype=torch.bool)
        allowed[10] = False
        mask[4, 3] = True
        enable_retreat(
            obs, mask, torch.tensor([1, 1, 1, 0, 0], dtype=torch.bool), allowed
        )
        self.assertEqual(mask[:, 3].tolist(), [True, False, False, False, True])
        self.assertEqual(mask[:, 11].tolist(), [True, False, False, False, False])
        self.assertFalse(mask[:, 10].any())

    def test_exchange(self):
        obs, mask = situation(2)
        mask[:, [3, 10, 11]] = True
        f = Footwork(["reset", "pursuit"], "cpu")

        def step():
            permitted = f.choose(obs, mask)
            self.assertTrue(torch.equal(permitted[1], mask[1]))
            self.assertFalse((permitted & ~mask).any())
            act = permitted.long().argmax(1)
            f.record(act)
            return act[0].item()

        self.assertEqual([step() for _ in range(3)], [0, 0, 23])
        obs[0, 83] = 0
        for _ in range(35):
            self.assertEqual(step(), 0)
        obs[0, 83] = 1
        self.assertEqual([step() for _ in range(5)], [0, 0, 0, 0, 23])
        self.assertEqual([step() for _ in range(3)], [0, 0, 3])
        self.assertEqual([step() for _ in range(3)], [0, 0, 23])

    def test_turn_direction_and_recheck(self):
        obs, mask = situation(2)
        mask[:, [6, 7]] = True
        obs[:, 207] = torch.tensor([0.31, -0.31])
        f = Footwork(["reset"] * 2, "cpu")
        self.assertEqual(f.choose(obs, mask).long().argmax(1).tolist(), [6, 7])
        obs[:, 207] = 0
        f.choose(obs, mask)
        f.choose(obs, mask)
        obs[:, 207] = 0.31
        self.assertFalse(f.choose(obs, mask)[:, 23].any())

    def test_pivot_uses_opponent_bearing_and_waits_for_a_new_attack(self):
        obs, mask = situation(4)
        mask[:, [3, 6, 7, 10, 11]] = True
        obs[:, 207] = torch.tensor([0.13, -0.13, 0.13, 0.13])
        obs[:, 208] = 0.29
        obs[2, 182] = 1
        f = Footwork(["pivot", "pivot", "pivot", "align"], "cpu")
        f.record(torch.full((4,), 23))
        exit_action = f.choose(obs, mask).long().argmax(1)
        self.assertEqual(exit_action.tolist(), [10, 11, 23, 23])
        f.record(exit_action)
        obs[:, 83] = 0
        mask[:, 1:] = False
        self.assertTrue(f.choose(obs, mask)[:, 0].all())
        obs[:, 83] = 1
        mask[:, [1, 3, 6, 7, 10, 11, 23]] = True
        self.assertTrue(f.choose(obs, mask)[:2, 23].all())

    def test_trigger_and_return(self):
        obs, mask = situation(5)
        mask[:, [3, 6, 7, 10, 11]] = True
        obs[:, 207] = 0.18
        obs[:, 208] = 0.31
        obs[1, 181] = 1  # A visible windup vetoes the exit.
        obs[2, 221] = 0.1  # Too little time remains.
        mask[3, 10] = False  # Wall or disabled motion.
        f = Footwork(["counterstep"] * 5, "cpu")
        f.record(torch.tensor([23, 23, 23, 23, 0]))
        choices = f.choose(obs, mask)
        self.assertEqual(choices[:, 10].tolist(), [True, False, False, False, False])
        f.record(choices.long().argmax(1))
        self.assertEqual(f.choose(obs, mask)[0].nonzero().flatten().tolist(), [6])
        obs[0, 207] = 0
        self.assertEqual(f.choose(obs, mask)[0].nonzero().flatten().tolist(), [23])
        f.record(torch.tensor([23, 0, 0, 0, 0]))
        self.assertFalse(f.returning.any())

    def test_rival_movement_alone_is_not_an_exit(self):
        x = np.zeros((8, 111))
        x[:, 3] = 1
        x[:, 36] = 0.5
        x[2:, 36] = 0.8
        x[1, 88] = 3
        x[4, 88] = 27
        x[5:, 72] = 1
        row = dict(seat=0, ticks=7, points=1, against=0)
        self.assertFalse(measure(x, row)["exits"][0]["opened"])
        x[2:, 0] = -0.12
        self.assertTrue(measure(x, row)["exits"][0]["opened"])
        self.assertTrue(measure(x, row)["exits"][0]["scored"])
