"""Checks for two live policy seats and the immutable boxing development panel."""

import os
import unittest

import numpy as np
import torch

from fighter.planner.boxing import COMBO, Boxing, checked_arena, choices, match_reward
from fighter.planner.spar import LINES, fixed, outcomes, schedule


class BoxingRules(unittest.TestCase):
    def test_require_complete_forward_impulse_once(self):
        from fighter.planner.task import confirmed_contact

        previous = torch.tensor([-1, 28, 47, 45, 50, 44, 49])
        age = torch.tensor([-1, 38, 50, 50, 50, 50, 50])
        impulse = torch.tensor([0.0, 3.2, -0.5, 0.99, 2.4, 1.0, 5.3])
        self.assertEqual(
            confirmed_contact(previous, age, impulse, 50).tolist(),
            [False, False, False, False, False, True, True],
        )

    def test_video_points_require_a_new_strike(self):
        from fighter.planner.spar_video import check_points

        starts = np.zeros((20, 2), dtype=int)
        starts[0, 0] = 21
        starts[10, 0] = 24
        points = np.zeros_like(starts)
        points[5:, 0] = 1
        impulse = points * 4.0
        check_points(points, impulse, starts)
        points[16:, 0] = 2
        with self.assertRaises(ValueError):
            check_points(points, impulse, starts)
        impulse[16:, 0] += 1.15
        check_points(points, impulse, starts)
        starts[10, 0] = 0
        with self.assertRaises(ValueError):
            check_points(points, impulse, starts)

    def test_approach_is_personal_once_and_only_when_stable(self):
        from fighter.planner.boxing import EntryBonus

        xy = torch.tensor([[0.0, 0.0], [0.8, 0.0], [0.0, 0.0], [0.57, 0.0]])
        entry = EntryBonus(xy, torch.arange(4) ^ 1)
        up = torch.ones(4, dtype=torch.bool)
        end = ~up
        xy[0, 0] = 0.15
        xy[2, 0] = 0.1
        self.assertFalse(entry.step(xy, ~up, end).any())
        torch.testing.assert_close(
            entry.step(xy, up, end), torch.tensor([0.06, 0.0, 0.0, 0.0])
        )
        self.assertFalse(entry.step(xy, up, end).any())
        self.assertFalse(entry.step(xy, up, ~end).any())
        self.assertGreater(entry.step(xy, up, end)[0], 0)

    def test_paired_qualification(self):
        import json

        from fighter.planner.boxing import DATA, FIT, PUNCHES, VERSION
        from fighter.planner.punches import contract

        result = json.loads(FIT.read_text())
        self.assertEqual(result["adapters"], contract(PUNCHES))
        self.assertEqual(result["version"], VERSION)
        with np.load(DATA / "guard_trials.npz", allow_pickle=False) as data:
            metrics = data["metrics"]
        for x, row in zip(metrics, result["groups"], strict=True):
            self.assertEqual(x.shape, (144, 7))
            self.assertEqual(row["hits"], x[:, 0].sum())
            self.assertEqual(row["passed"], (x[:, 3:5] == 1).all(1).sum())
            self.assertAlmostEqual(row["impulse_ns"], float(x[:, 1].mean()), places=5)
        self.assertGreater(result["interval95"]["clean_hit_rate"][0], 0)
        self.assertLess(result["interval95"]["impulse_ns"][0], 0)

    def test_scoring_is_symmetric(self):
        points = torch.tensor([1.0, 0.0, 0.0, 2.0, 3.0, 1.0, 0.0, 0.0])
        delta = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0])
        lost = torch.tensor([False, False, False, False, True, False, True, True])
        terminal = torch.tensor([False, True, True, True])
        reward = match_reward(delta, lost, points, terminal)
        torch.testing.assert_close(reward[::2], torch.tensor([0.15, -0.75, -0.6, 0.0]))
        torch.testing.assert_close(reward[::2], -reward[1::2])
        result = outcomes(points.numpy().reshape(-1, 2), lost.numpy().reshape(-1, 2))
        np.testing.assert_array_equal(result, [1, -1, -1, 0])

    def test_masks_and_fixed(self):
        mask = torch.ones(5, 33, dtype=torch.bool)
        mask[-1, 1:] = False
        mask[:2, 2] = False
        valid = choices(
            mask,
            torch.tensor([0.55, 0.55, 0.95, 0.8, 0.55]),
            torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0]),
            torch.tensor([False, True, False, False, False]),
        )
        self.assertTrue(valid[0, COMBO])
        self.assertEqual(valid[1].sum().item(), 1)
        self.assertEqual(valid[-1].sum().item(), 1)
        self.assertEqual(
            fixed(valid, torch.full((5,), COMBO)).tolist(), [COMBO, 0, 2, 6, 0]
        )

    def test_balanced_panel(self):
        gaps, seeds, yaw, side, line = schedule()
        self.assertEqual(len(seeds), 2 * 8 * len(LINES))
        for seed in set(seeds):
            take = seeds == seed
            self.assertEqual(len(set(yaw[take])), 1)
            self.assertEqual(len(set(gaps[take])), 1)
            self.assertEqual(
                len(set(zip(line[take], side[take], strict=True))), 2 * len(LINES)
            )

    @unittest.skipUnless(
        os.getenv("G1_BOX_TEST") == "1",
        "Needs GPU, measured boxing check and compiled native trainer",
    )
    def test_double_and_independent_reset(self):
        from fighter.planner.arena import gpu
        from fighter.planner.puffer5 import Trainer
        from fighter.planner.reset import Starts

        with gpu():
            n = 16
            a = checked_arena(n)
            m = Boxing(a, clean=True)
            m.start(np.full(n, 0.56), np.arange(n))
            pool = Starts(m)
            actions = torch.zeros(n * 2, dtype=torch.long, device="cuda")
            actions[::2] = COMBO
            m.advance(actions, m.observe()[1])
            self.assertTrue((m.started[::2] == 21).all())
            self.assertTrue(m.pending[::2].all())
            self.assertFalse(m.pending[1::2].any())
            self.assertTrue((m.observe()[1][::2].sum(1) == 1).all())
            m.elapsed[:2] = 599
            actions.zero_()
            m.advance(actions, m.observe()[1])
            self.assertTrue(a.done[0])
            pool.recycle()
            self.assertFalse(m.pending[0])
            self.assertTrue(m.pending[2])
            self.assertTrue((m.terminal[:2] == 1).all())
            for _ in range(44):
                m.advance(actions, m.observe()[1])
            self.assertFalse(m.pending.any())
            self.assertEqual(m.started[0].item(), 0)
            self.assertTrue((m.started[2::2] == 24).all())
            self.assertFalse(m.errors.any())
            # Both sides of the very same world contribute to one native PPO update.
            t = Trainer(2 * n, 16)
            before = t.state()["weights"]
            for i in range(16):
                obs, mask, _ = m.observe()
                act, _ = t.forward(i, obs, m.reward, m.terminal, mask.byte())
                self.assertEqual(act.shape, (2 * n,))
                m.advance(act, mask)
                torch.testing.assert_close(m.reward[::2], -m.reward[1::2])
                pool.recycle()
            t.update()
            self.assertFalse(np.array_equal(before, t.state()["weights"]))
            self.assertFalse(m.errors.any())
            a.check()
