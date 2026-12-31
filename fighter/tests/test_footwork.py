"""Footwork is a separate experiment and cannot alter the five-skill league."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from fighter.league import RUNS, review, timing
from fighter.league import footwork as f
from fighter.league.arena import ACTIONS, WIDTH, bout, constant, make_arena, state
from fighter.league.benchmark import DEV, FINAL
from fighter.league.learn import Paired, weights
from fighter.league.train import write_json


class TestStep(unittest.TestCase):
    def test_motion(self):
        q = f.reference(*f.SEGMENT)
        self.assertEqual(q.shape, (99, 36))
        np.testing.assert_allclose(q[0], f.nominal())
        np.testing.assert_allclose(q[-1, 1:], q[0, 1:], atol=1e-8)
        np.testing.assert_allclose(np.linalg.norm(q[:, 3:7], axis=1), 1)
        self.assertAlmostEqual(q[-1, 0], 0.32)
        for args in (
            (13, 0, 0.3),
            (13, 32, float("nan")),
            (-2, 1, 0.32),
            (9999, 8, 0.32),
        ):
            with self.assertRaises(ValueError):
                f.reference(*args)

    def test_observations_and_two_sided_physics(self):
        old = make_arena()
        env = f.arena()
        for e in (old, env):
            e.reset(seed=1537, options={"side": 0})
        self.assertEqual(len(ACTIONS), 5)
        for side in range(2):
            np.testing.assert_array_equal(state(old, side), state(env, side))
        self.assertTrue(env.action_masks()[f.STEP])
        self.assertFalse(env.masks_for(1)[f.STEP])
        env.two_sided = True
        self.assertTrue(env.masks_for(1)[f.STEP])
        hold = constant("hold")
        seen = []

        def opponent(x, scores, index):
            seen.append((index, x[176:181].tolist()))
            return f.STEP

        rows, result = bout(
            env,
            hold,
            "symmetric",
            hold,
            1537,
            0,
            seconds=0.4,
            decide=lambda *_: f.STEP,
            opponent_decide=opponent,
        )
        self.assertEqual(result["ticks"], 20)
        self.assertEqual(len(rows), 1)
        self.assertEqual(seen, [(0, [1, 0, 0, 0, 0])])
        for side in range(2):
            self.assertEqual(env.world.controllers[side].skill, "step_forward")
            self.assertEqual(state(env, side).shape, (WIDTH,))
            self.assertFalse(state(env, side)[176:181].any())
        self.assertEqual(result["points"] + result["against"], 0)

    def test_countdown_only_after_explicit_trigger(self):
        x = np.zeros(WIDTH)
        x[103], x[183] = 1, 0.80
        scores = np.array([0, 0, 1, 0, 0])
        choose = f.DelayedStep(8)
        self.assertEqual([choose(x, scores, i) for i in range(11)], [2] * 11)
        x[178] = 1
        choose = f.DelayedStep(8)
        self.assertEqual(
            [choose(x, scores, i) for i in range(12)], [2] + [0] * 8 + [f.STEP, 2, 2]
        )
        choose = f.DelayedStep(2)
        self.assertEqual(choose(x, scores, 1), 0)
        x[183] = 0.7
        self.assertEqual(choose(x, scores, 2), 2)
        x[183] = 0.8
        self.assertEqual(choose(x, scores, 3), 2)

    def test_qualification_requires_all_delays_and_pushes(self):
        with tempfile.TemporaryDirectory() as d, patch.object(f, "STORE", Path(d)):
            trials = [
                {
                    "seed": s,
                    "push_n": n,
                    "segment": list(f.SEGMENT),
                    "simulation_pass": True,
                }
                for s in (11, 33, 55, 77)
                for n in (0, 40, 80)
            ]
            path = Path(d) / "footwork_push.json"
            evidence = {"trials": trials, "step_sha256": f.step_digest()}
            write_json(path, evidence)
            self.assertEqual(len(f.qualified()), 12)
            trials[1]["simulation_pass"] = False
            write_json(path, evidence)
            with self.assertRaises(ValueError):
                f.qualified()
            trials[1] = trials[0]
            write_json(path, evidence)
            with self.assertRaises(ValueError):
                f.qualified()


class TestTiming(unittest.TestCase):
    def test_learner_and_resume(self):
        torch.set_num_threads(1)
        net = Paired(None, choices=len(timing.OPTIONS), initial=0)
        x = np.zeros(WIDTH, np.float32)
        x[183] = 0.9
        scores = np.array([0, 0, 1, 0, 0])
        choose = timing.Approach(weights(net.actor), shift=4)
        self.assertEqual(
            [choose(x, scores, i) for i in range(11)], [2] + [0] * 8 + [5, 2]
        )
        stats = net.update([[(x, 0, 0.0, 20)], [(x, 4, 6.0, 20)]])
        self.assertEqual(stats["comparisons"], 1)
        restored = Paired(None, choices=len(timing.OPTIONS), initial=0)
        restored.restore(net.save())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trial.npz"
            spec = {"options": list(timing.OPTIONS), "league": {"width": WIDTH}}
            timing.save_policy(path, weights(restored.actor), spec)
            loaded = timing.load_policy(path, spec)
            for a, b in zip(weights(net.actor), loaded, strict=True):
                np.testing.assert_array_equal(a, b)
            with self.assertRaises(ValueError):
                timing.load_policy(path, {"options": []})
            timing.save_policy(path, constant("hold"), spec)
            with self.assertRaises(ValueError):
                timing.load_policy(path, spec)

    def test_interactive_step_restarts_and_records(self):
        from fighter.demo import LiveSimulation
        from fighter.league.train import export

        with tempfile.TemporaryDirectory() as d, patch.object(f, "qualified"):
            path = Path(d) / "selector.npz"
            export(path, constant("left_punch"))
            world = make_arena().world
            live = LiveSimulation(world, path, Path(d), footwork=True)
            live.command(
                {"type": "record_start", "source": "scripted_test", "seed": 44}
            )
            self.assertIn("step_forward", live.state()["skills"])
            self.assertTrue(
                live.command(
                    {
                        "type": "skill",
                        "player": 0,
                        "skill": "step_forward",
                        "source": "scripted_test",
                    }
                )["accepted"]
            )
            live.advance()
            self.assertEqual(live.selector.decisions, 1)
            self.assertEqual(live.state()["active"], ["step_forward", "left_punch"])
            live.command({"type": "record_stop"})
            meta = json.loads((Path(live.last_recording) / "metadata.json").read_text())
            self.assertEqual(meta["opponent"]["approach"], "delayed")
            self.assertIn("step_forward", meta["loaded_clips_sha256"])
            live.command({"type": "reset"})
            live.advance()
            self.assertEqual(live.selector.decisions, 1)

    def test_training_pairs_and_disjoint_starts(self):
        fixed = {
            k: None
            for k in ("previous", "left_punch", "right_punch", "right_kick", "random")
        }
        jobs = list(timing.tasks(None, fixed, 24, 1))
        self.assertEqual(len(jobs), 24)
        for a, b in zip(jobs[::2], jobs[1::2], strict=True):
            self.assertEqual(a[2:], b[2:])
            self.assertEqual(a[1], 0)
            self.assertTrue(0 < b[1] < len(timing.OPTIONS))
            self.assertLess(a[4], timing.EVALUATION)
        panels = [set(DEV), set(FINAL), *(set(seeds) for seeds, _ in f.PANELS.values())]
        self.assertEqual(len(set.union(*panels)), sum(map(len, panels)))

    def test_promotion(self):
        base = [
            {
                "rival": "parent",
                "side": side,
                "seed": seed,
                "outcome": 0,
                "fell": False,
                "ring_out": False,
            }
            for side in range(2)
            for seed in range(8)
        ]
        wins = [dict(row, outcome=1) for row in base]
        self.assertTrue(timing.promote(wins, base, base))
        self.assertFalse(timing.promote(wins, wins, base))
        self.assertFalse(timing.promote(wins, base, wins))
        wins[0]["fell"] = True
        self.assertFalse(timing.promote(wins, base, base))

    def test_pause(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(timing, "STORE", Path(d)),
            patch.object(timing, "OUT", Path(d) / "timing"),
            patch.object(f, "arena") as arena,
        ):
            (Path(d) / "STOP").touch()
            timing.train(batches=1)
            arena.assert_not_called()


class TestLocalReview(unittest.TestCase):
    def test_only_current_panels_and_completed_intervals(self):
        with tempfile.TemporaryDirectory() as d:
            store = Path(d)
            self.assertIsNone(review.record(store, 10))
            for method in RUNS:
                (store / method).mkdir()
                write_json(
                    store / method / "status.json", {"active_seconds": 42, "bouts": 20}
                )
            board = {
                "leader": RUNS[0],
                "best": {m: {"player": m, "score": 0.5} for m in RUNS},
            }
            write_json(store / "board.json", board)
            rows = [
                {"first": RUNS[0], "second": m, "bouts": 16, "draws": 16}
                for m in RUNS[1:]
            ]
            write_json(store / "crossplay.json", rows[:1])
            self.assertIsNone(review.record(store, 10))
            write_json(store / "crossplay.json", rows)
            first = review.record(store, 10)
            self.assertEqual(first["draws"], 32)
            self.assertIsNone(review.record(store, 10809))
            second = review.record(store, 10810)
            self.assertTrue(any("did not advance" in flag for flag in second["flags"]))
            self.assertEqual(second["training"]["ppo"]["added_bouts"], 0)
            (store / "STOP").touch()
            self.assertIsNone(review.record(store, 22000))
            self.assertEqual(len(list((store / "reviews").glob("*.json"))), 2)
            self.assertEqual(
                json.loads(max((store / "reviews").glob("*.json")).read_text()),
                second,
            )
