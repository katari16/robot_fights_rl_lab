"""Tests for the independent G1 discrete move scheduler."""

import copy
import json
import os
import unittest

import numpy as np
import torch

from fighter.planner import ACTIONS
from fighter.planner.boxing import DATA
from fighter.planner.repertoire import (
    COMMANDS,
    LIMB,
    NAMES,
    PLANS,
    Combat,
    admitted,
    checked_combat,
)
from fighter.planner.spar_video import check_points


class CombatTests(unittest.TestCase):
    def test_command_contract(self):
        self.assertEqual(len(COMMANDS), 33)
        self.assertEqual(len(set(PLANS)), 33)
        self.assertEqual(len(set(NAMES)), len(NAMES))
        self.assertEqual(
            COMMANDS[16:20],
            ("left_side_kick", "left_front_kick", "right_side_kick", "right_knee"),
        )
        self.assertEqual(COMMANDS[32], "emote")
        self.assertEqual(ACTIONS[18], "right_front_kick")
        self.assertEqual(ACTIONS[32], "guard")
        self.assertEqual(PLANS[0], ())
        self.assertEqual(PLANS[1], ("neutral",))
        self.assertTrue(all(k in NAMES for seq in PLANS for k in seq))
        self.assertEqual([LIMB[seq[0]] for seq in PLANS[16:20]], [5, 5, 4, 6])
        self.assertEqual([len(x) for x in PLANS[25:32]], [2, 6, 1, 2, 2, 2, 2])
        self.assertEqual(PLANS[29], ("left_hook", "right_hook"))
        self.assertEqual(PLANS[31], ("left_body_hook", "left_hook"))

    def test_admission_checks_every_command(self):
        report = json.loads((DATA / "combat_check.json").read_text())
        self.assertEqual(admitted(report), list(range(33)))
        for key, value in (
            ("passed", 0),
            ("clean", 0),
            ("limit_rad", 0.02),
            ("speed_ratio", 1.01),
        ):
            bad = copy.deepcopy(report)
            bad["groups"]["right_knee"][key] = value
            self.assertNotIn(19, admitted(bad))
        report["groups"]["right_side_kick"]["id"] = 17
        with self.assertRaises(ValueError):
            admitted(report)

    def test_leg_strike_confirmation(self):
        starts = np.zeros((21, 2), dtype=int)
        starts[0] = [16, 19]
        starts[10] = [17, 18]
        points = np.cumsum(np.isin(np.arange(21), [7, 17]))[:, None] * np.ones((1, 2))
        check_points(points, points * 1.1, starts, (16, 17, 18, 19))
        with self.assertRaises(ValueError):
            check_points(points, points * 1.1, starts)
        starts[10] = 0
        with self.assertRaises(ValueError):
            check_points(points, points * 1.1, starts, (16, 17, 18, 19))

    @unittest.skipUnless(os.getenv("G1_BOX_TEST") == "1", "Needs GigaBrain and Warp")
    def test_queue_recovery_and_bell(self):
        from fighter.planner.arena import gpu
        from fighter.planner.reset import Starts

        with gpu():
            a, enabled = checked_combat(8)
            m = Combat(a, enabled=enabled)
            m.start(np.full(8, 0.565), np.arange(8))
            pool = Starts(m)
            obs, mask, _ = m.observe()
            self.assertEqual(obs.shape, (16, 223))
            self.assertTrue(mask[:, 16:19].all())
            self.assertFalse(mask[:, 19].any())
            self.assertFalse(mask[:, 32].any())
            act = torch.zeros_like(m.ids)
            act[::2] = 26
            m.advance(act, mask)
            self.assertEqual(m.started[0].item(), NAMES.index(PLANS[26][0]))
            self.assertTrue((m.observe()[1][::2].sum(1) == 1).all())
            m.elapsed[:2] = 599
            act.zero_()
            m.advance(act, m.observe()[1])
            pool.recycle()
            self.assertFalse(m.queue[0].any())
            self.assertTrue(m.queue[2].any())
            for _ in range(a.repertoire.lens[NAMES.index(PLANS[26][0])] - 1):
                m.advance(act, m.observe()[1])
                torch.testing.assert_close(m.reward[::2], -m.reward[1::2])
            self.assertTrue((m.started[2::2] == NAMES.index(PLANS[26][1])).all())
            self.assertEqual(m.started[0].item(), 0)
            self.assertFalse(m.errors.any())
            a.check()
