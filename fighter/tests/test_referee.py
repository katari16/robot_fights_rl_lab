"""Regression tests for the pinned G1 referee and paired evaluation."""

import os
import unittest

import numpy as np
import torch

from fighter.planner.eval_counter import compare, describe
from fighter.planner.referee import IMPACTS, Rules
from fighter.planner.repertoire import LIMB, NAMES


class ReviewTests(unittest.TestCase):
    def test_strike_metadata(self):
        self.assertEqual(set(IMPACTS), set(LIMB))
        for name, (_, _, _, limb) in IMPACTS.items():
            self.assertEqual(limb, {2: 1, 3: 2, 4: 4, 5: 3, 6: 4}[LIMB[name]])

    def test_evasion(self):
        x = np.zeros((80, 111), np.float32)
        x[:, 36] = 0.54
        x[1, 91] = NAMES.index("right_punch")
        x[2:17, 101] = 0.2
        x[7:9, 106] = 0.075
        self.assertEqual(describe(x, 0)["active_dodges"], 0)
        x[9, 106] = 0.075
        self.assertEqual(describe(x, 0)["active_dodges"], 1)
        x[16:, 80] = 1
        self.assertEqual(describe(x, 0)["active_dodges"], 0)
        x[16:, 80] = 0
        x[:, 36] = 1.1
        self.assertEqual(describe(x, 0)["defenses"], 0)

    def test_bootstrap_pairs(self):
        x = np.zeros((50, 111), np.float32)
        x[-1, 72] = 2
        rows = [describe(x, j) for j in (0, 1)]
        control = [describe(np.zeros_like(x), j) for j in (0, 1)]
        self.assertEqual(compare(rows, control)["margin"], [0.0, 0.0, 0.0])


@unittest.skipUnless(os.environ.get("G1_RULES_GPU") == "1", "needs built CUDA referee")
class RulesTests(unittest.TestCase):
    def test_reward(self):
        delta = torch.tensor([1.0, 2.0, 3.0, 5.0, 100.0, -100.0], device="cuda")
        falls = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], device="cuda")
        out = torch.empty_like(delta)
        Rules().launch("normalized", 6, delta, falls, out, 6)
        np.testing.assert_allclose(out.cpu(), [-0.02, 0.01, -0.02, 0.01, 1.0, -1.0])

    def test_contact_entry_rearms_after_separation(self):
        rules = Rules()

        def ints(items):
            return torch.tensor(items, device="cuda", dtype=torch.int32)

        # One glove to torso pair, duplicated and in reverse order. A foot
        # and a torso contact the floor in the other world.
        tags = ints(
            [[0, 1, 0, 0, 0], [1, 31, -1, 2, 0], [0, 2, 2, 0, 0], [-1, 0, -1, 0, 1]]
        )
        pairs = ints([[3, 2], [1, 3], [0, 1], [1, 0]])
        worlds = ints([1, 1, 0, 0])
        seen = torch.full((2, 4, 4), -2, dtype=torch.int32, device="cuda")
        facts = seen.new_zeros((2, 21))
        for tick, count, new in [(1, 4, 1), (2, 4, 0), (3, 2, 0), (4, 4, 1)]:
            facts.zero_()
            rules.launch(
                "gather",
                4,
                ints([count]),
                worlds,
                pairs,
                tags,
                seen,
                facts,
                ints([tick]),
                4,
                4,
            )
            self.assertEqual(facts[0, 4].item(), new)
            if new:
                self.assertEqual(facts[0, 5].item(), 1)
            self.assertEqual(facts[1, :5].tolist(), [1, 0, 0, 1, 0])

    def test_contact_entries_and_counts(self):
        # Fixture contacts drive the same compiled CUDA substep as the simulator.
        rules = Rules()

        def zero(*shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device="cuda")

        n = 8
        facts = zero(n, 21)
        states = zero(n, 128)
        errors = zero(n)
        ended = zero(n, dtype=torch.bool)
        totals = zero(2 * n, 8, dtype=torch.float32)
        q = zero(2 * n, 36, dtype=torch.float32)
        q[:, 2] = 0.755
        pos = zero(n, 3, 3, dtype=torch.float32)
        pos[:, 2, 0] = 0.5
        cvel = zero(n, 3, 6, dtype=torch.float32)
        cvel[:, 1, 3] = 2.0
        cvel[2, 1, 3] = 1.74
        tags = torch.tensor(
            [
                [0, 1, 0, 0, 0],
                [1, 2, -1, 2, 0],
                [0, 1, 3, 0, 0],
                [1, 2, -1, 0, 0],
                [0, 1, 4, 0, 0],
            ],
            device="cuda",
            dtype=torch.int32,
        )
        clips = q.new_tensor([[12, 10, 10, 1], [12, 10, 10, 4], [12, 10, 10, 3]])
        skill = zero(2 * n, dtype=torch.long)
        skill[2] = 1
        skill[10] = 2
        frame = zero(2 * n, dtype=torch.long) + 12
        frame[6] = 35
        active = zero(2 * n, dtype=torch.bool).fill_(True)
        step = zero(1)
        facts[:6, 4] = 1
        facts[:6, 5] = torch.tensor([1, 11, 1, 1, 3, 21], device="cuda")
        # Lane 6 falls without a get-up controller. Lane 7 stays upright.
        q[12, 4] = 0.85
        q[12, 2] = 0.12
        facts[6, 2] = 7

        def judge():
            step.add_(1)
            rules.launch(
                "judge",
                n,
                states,
                facts,
                tags,
                clips,
                q,
                pos,
                cvel,
                skill,
                frame,
                active,
                step,
                totals,
                ended,
                errors,
                n,
                5,
                3,
                0,
                0.755,
            )

        judge()
        # Even another enter event during the same apex cannot score twice.
        judge()
        facts[:6, 4] = 0
        for _ in range(1850):
            judge()
        self.assertFalse(errors.any())
        np.testing.assert_equal(totals[::2, 0].cpu().numpy(), [1, 2, 0, 0, 0, 2, 0, 0])
        self.assertEqual(totals[12, 1].item(), 1)
        self.assertEqual(totals[13, 0].item(), 5)
        self.assertTrue(ended[6].item())

    def test_frozen_parity(self):
        from fighter.planner.arena import gpu
        from fighter.planner.evaluate import weights
        from fighter.planner.puffer5 import Trainer
        from fighter.planner.repertoire import COMMANDS
        from fighter.planner.tactics import IMPACT, Frozen

        with gpu():
            t = Trainer(16, 16)
            t.actions_registry = COMMANDS
            weights(t, IMPACT)
            rival = Frozen(IMPACT, 16)
            obs = torch.randn(16, 223, device="cuda")
            zero = obs.new_zeros(16)
            mask = torch.ones((16, 33), dtype=torch.uint8, device="cuda")
            for i in range(16):
                _, logits = t.forward(i, obs, zero, zero, mask)
                torch.testing.assert_close(rival(obs), logits, atol=2e-5, rtol=2e-5)
                obs.normal_()
