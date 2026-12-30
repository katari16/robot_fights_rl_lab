"""Regression checks for two-sided evaluation, follow-up training and spectating."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fighter.league import approach_check, followup, footwork, spectate, timing
from fighter.league.arena import WIDTH, constant, make_arena
from fighter.league.benchmark import DEV, FINAL
from fighter.league.response import REPLICATION


def choice(index):
    bias = np.zeros(len(timing.OPTIONS), np.float32)
    bias[index] = 1
    return (np.zeros((len(bias), WIDTH), np.float32), bias)


class TestFollowUp(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros(WIDTH, np.float32)
        self.x[183] = 0.83
        self.x[102] = 0.4
        self.scores = np.array([0, 0, 1, 0, 0])

    def test_decision_window(self):
        self.assertTrue(followup.eligible(self.x))
        for index, value in [
            (98, 0.1),
            (102, 0.25),
            (102, 0.84),
            (183, 0.67),
            (184, -0.36),
            (184, 0.36),
        ]:
            x = self.x.copy()
            x[index] = value
            self.assertFalse(followup.eligible(x))
        self.x[99] = 0.1
        self.assertTrue(followup.eligible(self.x))

    def test_preserve_opening_then_intervene_once(self):
        actor = followup.FollowUp(choice(2), choice(3))
        self.assertEqual(actor(self.x, self.scores, 0), 2)
        self.assertEqual(actor(self.x, self.scores, 1), footwork.STEP)
        self.assertIsNone(actor.index)
        actions = [actor(self.x, self.scores, i) for i in range(2, 12)]
        self.assertEqual(actions, [0] * 5 + [footwork.STEP] + [2] * 4)
        self.assertEqual(actor.index, 2)

    def test_countdown_and_cancellation(self):
        actor = followup.FollowUp(choice(1), choice(4))
        self.assertEqual(
            [actor(self.x, self.scores, i) for i in range(4)], [2, 0, 0, 0]
        )
        self.assertIsNone(actor.index)
        self.assertEqual(actor(self.x, self.scores, 4), 0)
        self.x[184] = 0.38
        self.assertEqual(actor(self.x, self.scores, 5), 2)
        self.x[184] = 0
        self.assertEqual(
            [actor(self.x, self.scores, i) for i in range(6, 16)], [2] * 10
        )

    def test_pairs_and_seeds(self):
        fixed = {
            name: None for name in ("left_punch", "right_kick", "random", "previous")
        }
        jobs = list(followup.tasks(None, fixed, 24, 17))
        self.assertEqual(len(jobs), 24)
        for base, alt in zip(jobs[::2], jobs[1::2], strict=True):
            self.assertEqual(base[2:], alt[2:])
            self.assertEqual(base[1], 0)
            self.assertGreater(alt[1], 0)
            self.assertLess(base[4], followup.EVALUATION)
        panels = (DEV, FINAL, REPLICATION, approach_check.DUELS)
        self.assertEqual(len(set().union(*panels)), sum(map(len, panels)))

    def test_reject_incomplete_or_repeated_starts(self):
        rows = [{"seed": 21, "side": i, "rival": "rule"} for i in range(2)]
        approach_check.check(rows, ["rule"], [21])
        for bad in [rows[:1], rows * 2, [rows[0], rows[0]]]:
            with self.assertRaises(ValueError):
                approach_check.check(bad, ["rule"], [21])


class TestSpectator(unittest.TestCase):
    def test_tick_batches_emit_partial_tail(self):
        output = []
        recorder = spectate.Frames(output.append)
        for i in range(26):
            recorder.append((np.zeros(72), np.array([i, 0]), ["hold", "hold"]))
        recorder.flush()
        self.assertEqual([len(c["frames"]) for c in output], [25, 1])
        self.assertEqual(output[-1]["frames"][0][1], [25, 0])

    def test_simulation_matches_saved_fixture(self):
        fixture = json.loads(
            Path(approach_check.__file__).with_name("timing_fixture.json").read_text()
        )["mirror"]
        if not (
            timing.PARENT.is_file()
            and followup.OPENING.is_file()
            and (timing.STORE / "footwork_push.json").is_file()
        ):
            self.skipTest(
                "Install the optional timing checkpoints and qualify the step"
            )
        footwork.qualified()
        env = footwork.arena()
        env.two_sided = True
        chunks = []
        result = spectate.mirror(
            env,
            spectate.exported(timing.PARENT),
            timing.load_policy(followup.OPENING, timing.signature()),
            spectate.FIRST,
            chunks.append,
        )
        self.assertEqual(result["score"], [fixture["points"], fixture["against"]])
        self.assertEqual(result["outcome"], fixture["outcome"])
        self.assertEqual(
            sum(len(chunk["frames"]) for chunk in chunks), fixture["ticks"]
        )
        self.assertEqual(len(result["events"]), sum(result["score"]))
        self.assertIsNone(env.recording)

    def test_disconnect_and_retry(self):
        env = make_arena()

        def lost(_):
            raise BrokenPipeError()

        with self.assertRaises(BrokenPipeError):
            spectate.mirror(env, constant("left_punch"), None, 55, lost)
        self.assertIsNone(env.recording)

    def test_cached_matches_bound_to_seed_and_checkpoint(self):
        with patch.object(
            spectate, "roster", return_value={"a": ("Agent", None, None)}
        ):
            matches = spectate.Matches()
        with (
            patch.object(matches, "arena"),
            patch.object(spectate, "exported"),
            patch.object(
                spectate, "mirror", return_value={"ticks": 0, "score": [0, 0]}
            ) as simulate,
        ):
            one, two = [], []
            matches.stream("a", 1, one.append)
            matches.stream("a", 1, two.append)
            self.assertEqual(one, two)
            simulate.assert_called_once()
            for seed in range(2, 11):
                matches.stream("a", seed, two.append)
            self.assertEqual(len(matches.cache), 8)
            self.assertNotIn(("a", 1), matches.cache)
            with self.assertRaises(KeyError):
                matches.stream("../../outside", 1, two.append)

    def test_five_skill_roster_without_timing_files(self):
        with tempfile.TemporaryDirectory() as root:
            store = Path(root)
            (store / "board.json").write_text(
                json.dumps({"best": {"ppo": {"player": "ppo/step_000010"}}})
            )
            (store / "ppo").mkdir()
            (store / "ppo/step_000010.npz").touch()
            with patch.object(spectate, "STORE", store):
                self.assertEqual(list(spectate.roster()), ["ppo-10"])
