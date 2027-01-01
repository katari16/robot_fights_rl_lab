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

    def test_impact_reward_is_bounded_and_only_for_new_scores(self):
        from fighter.planner.repertoire import impact_margin

        scored = torch.tensor([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        impulse = torch.tensor([90.0, 0.0, 7.0, 50.0, 5.0, 2.0, 1.0, 100.0])
        credit = impact_margin(scored, impulse)
        torch.testing.assert_close(
            credit[::2], torch.tensor([0.0, 0.075, 0.045, -0.075])
        )
        torch.testing.assert_close(credit[::2], -credit[1::2])
        torch.testing.assert_close(
            impact_margin(torch.zeros_like(scored), impulse), torch.zeros_like(scored)
        )

    def test_revised_screen_and_queue(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from fighter.planner.supervise import next_job

        earlier = json.loads((DATA / "combat_check.json").read_text())
        later = json.loads((DATA / "combat_revised.json").read_text())
        self.assertTrue(later["revised"])
        self.assertEqual(admitted(later), list(range(33)))
        self.assertNotEqual(later["motion_sha256"], earlier["motion_sha256"])
        self.assertEqual(later["adapters"], earlier["adapters"])
        self.assertEqual(later["groups"]["double_uppercut"]["frames"], 64)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("fighter.planner.supervise.STORE", Path(folder)),
        ):
            for run in (
                "combat33",
                "combat33_close",
                "combat33_revised",
                "combat33_impact",
            ):
                _, _, args, _ = next_job(run)
                self.assertIn("--combat", args)
                self.assertEqual(
                    "--revised" in args, run in ("combat33_revised", "combat33_impact")
                )
                self.assertEqual("--impact" in args, run == "combat33_impact")
                self.assertEqual("--close-starts" in args, run == "combat33_close")

    def test_revised_clips_match_screened_candidates(self):
        from fighter.planner.motion_search import candidates
        from fighter.planner.refine_hook import replacement
        from fighter.planner.repertoire import clips, pack, references
        from fighter.planner.uppercut_test import variants

        g = pack(clips()["guard"])[55, 22:].copy()
        g[[0, 7]] = 0.02
        g[[1, 8]] = 0.25, -0.25
        g[[3, 10]] = -0.15
        earlier = references(g)
        later = references(g, revised=True)
        changed = {k for k in later if not np.array_equal(earlier[k], later[k])}
        self.assertEqual(
            changed, {"right_hook", "left_uppercut", "right_uppercut", "left_side_kick"}
        )
        expected = replacement(DATA / "right_refit_41892.json")
        expected["left_side_kick"] = candidates("plant", 20, 77112)[0][
            "left_side_kick@19"
        ]
        options = variants()
        for side in ("left", "right"):
            expected[side + "_uppercut"] = options[side + "_uppercut@9"]
        for key in changed:
            np.testing.assert_array_equal(later[key], expected[key])
            self.assertTrue(np.isfinite(later[key]).all())

    def test_close_changes_only_quarter_of_training_distances(self):
        from fighter.planner.boxing import opening
        from fighter.planner.repertoire import close_opening

        gaps, delays, yaw = opening(256, 419)
        other, delays2, yaw2 = close_opening(256, 419)
        np.testing.assert_array_equal(delays, delays2)
        np.testing.assert_array_equal(yaw, yaw2)
        np.testing.assert_array_equal(
            np.flatnonzero(gaps != other), np.arange(0, 256, 4)
        )
        self.assertTrue(((other[::4] >= 0.335) & (other[::4] <= 0.371)).all())
        self.assertEqual(len(other), 256)

    def test_combat_panel_includes_fixed_kick(self):
        from fighter.planner.spar import COMBAT_FIXED, COMBAT_LINES, schedule

        self.assertEqual(COMBAT_FIXED["kick"], 18)
        _, seeds, _, side, line = schedule(lines=COMBAT_LINES)
        self.assertEqual(len(seeds), 416)
        for key in ("sample", "greedy", *COMBAT_FIXED):
            for rival in COMBAT_FIXED:
                pairs = [
                    (s, i)
                    for s, i, j in zip(seeds, side, line, strict=True)
                    if COMBAT_LINES[j] == (key, rival)
                ]
                self.assertEqual(len(set(pairs)), 16)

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
