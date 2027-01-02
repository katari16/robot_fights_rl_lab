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

    def test_short_reference_is_latched(self):
        from fighter.planner.footwork import use_short_step

        q = torch.zeros(8, 36)
        q[::2, 0] = torch.tensor([0.65, 0.75, 0.85, 0.95])
        skills = torch.tensor([CLIPS.index("step_forward"), CLIPS.index("guard")] * 4)
        self.assertEqual(
            use_short_step(q, skills, torch.arange(8) ^ 1).tolist(),
            [True, False, True, False, False, False, False, False],
        )

    @unittest.skipUnless(
        os.getenv("G1_PUNCH_TEST") == "1", "Needs GPU and specialist weights"
    )
    def test_range_step_entry_and_reset(self):
        from fighter.planner.arena import Arena, gpu
        from fighter.planner.reset import Starts
        from fighter.planner.task import Match

        with gpu():
            arena = Arena(
                8,
                punches=[DATA / f"{side}_punch.json" for side in ("left", "right")],
                range_step=True,
            )
            match = Match(arena)
            match.start([0.55, 0.65, 0.75, 0.85] * 2, np.arange(8))
            pool = Starts(match)
            _, mask, _ = match.observe()
            self.assertEqual(mask[::2, 2].tolist(), [False, True, True, True] * 2)
            actions = torch.zeros(16, dtype=torch.long, device="cuda")
            actions[::2] = mask[::2, 2].long() * 2
            match.advance(actions, mask)
            self.assertEqual(
                arena.tracker.short[::2].tolist(), [False, True, True, False] * 2
            )
            arena.step(98)
            # Closest two eligible steps stayed short after the distance changed.
            distance = (arena.q[::2, :2] - arena.q[1::2, :2]).norm(dim=1)
            self.assertTrue(((distance[1::4] > 0.48) & (distance[1::4] < 0.60)).all())
            self.assertTrue(((distance[3::4] > 0.45) & (distance[3::4] < 0.59)).all())
            arena.done[1] = True
            pool.recycle()
            self.assertEqual(
                arena.tracker.short[::2].tolist(),
                [False, False, True, False, False, True, True, False],
            )
            arena.check()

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
