"""Replay the published paired comparisons and check specialist state isolation."""

import json
import os
import unittest
from pathlib import Path

import numpy as np
import torch

from fighter.planner import CLIPS
from fighter.planner.paired import compare
from fighter.planner.punches import Punch
from fighter.planner.specialist import Reflection
from fighter.specialists.mirror import reflect

DATA = Path(__file__).resolve().parents[2] / "docs/experiments/fighter/native5"


class PunchTests(unittest.TestCase):
    def test_reflection(self):
        mirror = Reflection("cpu")
        state = (torch.randn(11, 36), torch.randn(11, 35), torch.randn(11, 3, 3))
        reflected = mirror.state(*state)
        np.testing.assert_array_equal(reflected[0].numpy(), reflect(state[0].numpy()))
        for original, result in zip(state, mirror.state(*reflected), strict=True):
            torch.testing.assert_close(original, result, rtol=0, atol=0)

    def test_published_trials(self):
        for skill in ("left_punch", "right_punch"):
            with self.subTest(skill=skill):
                raw = json.loads((DATA / f"{skill}_trials.json").read_text())
                result = compare(raw)
                self.assertEqual(
                    result, json.loads((DATA / f"{skill}.json").read_text())
                )
                for metric in ("peak_n", "forward_ns"):
                    self.assertGreater(
                        result["differences"][metric]["interval95"][0], 0
                    )
                raw["groups"][1]["trials"][0]["side"] = 1
                with self.assertRaisesRegex(ValueError, "Unmatched starts"):
                    compare(raw)
                raw["groups"][0]["trials"][0]["side"] = 1
                with self.assertRaisesRegex(ValueError, "both sides"):
                    compare(raw)

    def test_original_right_rejected(self):
        with self.assertRaisesRegex(ValueError, "stable paired improvement"):
            Punch(None, DATA / "right_original.json")

    @unittest.skipUnless(
        os.getenv("G1_PUNCH_TEST") == "1", "Needs GPU and specialist weights"
    )
    def test_mixed_starts_in_captured_controller(self):
        from fighter.planner.arena import Arena, gpu

        with gpu():
            arena = Arena(
                8, punches=[DATA / f"{side}_punch.json" for side in ("left", "right")]
            )
            actions = torch.tensor(
                [CLIPS.index(k) for k in ("left_punch", "right_punch", "hold", "guard")]
                * 4,
                device="cuda",
            )
            arena.reset([0.60] * 8, range(8))
            arena.step(50)
            self.assertTrue(arena.command(actions).all())
            # Simulate dirty histories left over from unrelated prior episodes.
            for specialist in arena.punches:
                specialist.actor.history.fill_(17)
                specialist.actor.raw.fill_(17)
            arena.controller.replay()
            self.assertTrue(torch.isfinite(arena.targets).all())
            for specialist in arena.punches:
                active = actions == specialist.skill
                history = specialist.actor.history
                self.assertTrue((history[active] == history[active, :1]).all())
                self.assertTrue((history[~active, 0] == 17).all())
                self.assertTrue((history[active, :, -29:] == 0).all())
            arena.step(35)
            self.assertTrue(torch.isfinite(arena.targets).all())
            arena.check()
