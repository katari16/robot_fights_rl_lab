"""Simulation selection, replay, exports and evaluation invariants."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from fighter.demo import LiveSimulation
from fighter.league import RUNS, benchmark, manage, train
from fighter.league.arena import (
    WIDTH,
    bout,
    exported,
    forward,
    make_arena,
    state,
)
from fighter.league.benchmark import DEV, FINAL, eligible, paired
from fighter.league.learn import METHODS, multistep, weights
from fighter.league.rollouts import anchors


class LeagueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.fixed = anchors()
        cls.env = make_arena()

    def test_decisions_are_simultaneous(self):
        env = self.env
        env.episode_steps = 1
        env.opponent_mode = "snapshot"
        seen = []

        class Other:
            def predict(self, *args, **kwargs):
                seen.append(env.world.controllers[0].skill)
                return 3, None

        env.pool = [Other()]
        env.reset(seed=123, options={"side": 0})
        env.step(2)
        self.assertEqual(seen, ["hold"])
        self.assertEqual(
            [c.skill for c in env.world.controllers], ["left_punch", "right_punch"]
        )

    def test_privileged_state_and_warm_start(self):
        self.env.reset(seed=45)
        for side in range(2):
            x = state(self.env, side)
            self.assertEqual(x.shape, (WIDTH,))
            self.assertGreater(x[183], 0.50)
            self.assertLess(x[183], 0.80)
            ref = self.fixed["reference"]
            ppo = METHODS["ppo"](ref)
            np.testing.assert_allclose(
                forward(ref, x[:108]), forward(weights(ppo.actor), x), atol=1e-5
            )

    def test_export_and_viewer(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "selector.npz"
            model = METHODS["paired"](None)
            train.export(path, weights(model.actor))
            x = np.zeros(WIDTH, dtype=np.float32)
            np.testing.assert_allclose(
                forward(exported(path), x),
                model.actor(torch.from_numpy(x)).detach().numpy(),
            )
            self.env.world.reset(0.65)
            live = LiveSimulation(self.env.world, path)
            live.advance()
            self.assertEqual(self.env.world.controllers[1].skill, "left_punch")
            with (
                patch("fighter.league.arena.contract", return_value={}),
                self.assertRaises(ValueError),
            ):
                exported(path)

    def test_terminal_bootstrap_and_time_discount(self):
        x = np.zeros(WIDTH, dtype=np.float32)
        es = [[(x, 0, 1.0, 10), (x, 1, 5.0, 180)], [(x, 0, -10.0, 10)]]
        _, _, r, g, _ = multistep(es)
        np.testing.assert_allclose(r.numpy(), [0.2 + 0.9995**10, 1.0, -2.0], atol=1e-5)
        self.assertTrue(torch.all(g == 0))

    def test_counterfactual_rollouts(self):
        policy = weights(METHODS["paired"](None).actor)
        base = bout(
            self.env, policy, "previous", self.fixed["previous"], 123, 0, 0.0, 0.4
        )
        alt = bout(
            self.env, policy, "previous", self.fixed["previous"], 123, 0, (0, 1), 0.4
        )
        np.testing.assert_array_equal(base[0][0][0], alt[0][0][0])
        self.assertNotEqual(base[0][0][1], alt[0][0][1])
        self.assertEqual(base[1]["ticks"], 20)

    def test_all_methods_resume(self):
        x = np.zeros(WIDTH, dtype=np.float32)
        examples = [[(x, 2, 6.0, 200)], [(x, 4, -6.0, 180)]]
        for name in RUNS:
            with self.subTest(method=name), tempfile.TemporaryDirectory() as d:
                learner = METHODS[name](self.fixed["reference"])
                learner.update(examples)
                saved = Path(d) / "state.pt"
                torch.save(learner.save(), saved)
                restored = METHODS[name](self.fixed["reference"])
                restored.restore(torch.load(saved, weights_only=True))
                torch.manual_seed(7)
                learner.update(examples)
                torch.manual_seed(7)
                restored.update(examples)
                for a, b in zip(
                    weights(learner.actor), weights(restored.actor), strict=True
                ):
                    np.testing.assert_array_equal(a, b)

    def test_opponents_and_holdout(self):
        with tempfile.TemporaryDirectory() as d, patch.object(train, "STORE", Path(d)):
            rows = train.lineup(self.fixed, None, {}, np.random.default_rng(42), 36, 1)
        self.assertFalse(set(DEV) & set(FINAL))
        self.assertNotIn("scripted", [x[0] for x in rows])
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual((a[0], a[2]), (b[0], b[2]))
            self.assertEqual((a[3], b[3]), (0, 1))
            self.assertGreater(a[2], max(FINAL))

    def test_paired_fixtures_and_guardrails(self):
        rows = [
            {"seed": i, "side": s, "rival": "r", "outcome": 1}
            for i in range(3)
            for s in (0, 1)
        ]
        base = [{**r, "outcome": 0} for r in rows]
        self.assertEqual(paired(rows, base)["interval95"], [0.5, 0.5])
        with self.assertRaises(ValueError):
            paired(rows, base[:-1])
        with self.assertRaises(ValueError):
            paired(rows + [rows[0]], base)
        ref = {
            "score": 0.4,
            "fall_rate": 0.0,
            "ring_out_rate": 0.0,
            "points_per_bout": 1.0,
        }
        self.assertFalse(eligible({**ref, "score": 0.5, "points_per_bout": 0.1}, ref))
        self.assertTrue(eligible({**ref, "score": 0.5}, ref))

    def test_supervisor_does_not_duplicate_or_override_stop(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(manage, "STORE", Path(d)),
            patch.object(manage, "spawn") as spawn,
            patch.object(manage, "session", return_value=True),
            patch.object(manage, "recover_stalled") as recover,
        ):
            manage.check()
            spawn.assert_not_called()
            self.assertEqual(recover.call_count, len(RUNS))
            recover.reset_mock()
            (Path(d) / "STOP").touch()
            with patch.object(manage, "session", return_value=False):
                manage.check()
                spawn.assert_not_called()
                recover.assert_not_called()

    def test_temporary_store_cannot_inspect_or_signal_live_trainers(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(manage, "STORE", Path(d)),
            patch.object(manage.subprocess, "run") as inspect,
            patch.object(manage.os, "killpg") as signal_group,
        ):
            for name in (*RUNS, *manage.AUXILIARY):
                manage.recover_stalled(name, 10**10)
            inspect.assert_not_called()
            signal_group.assert_not_called()

    def test_round_robin_is_symmetric_and_cached(self):
        ev = benchmark.Evaluator.__new__(benchmark.Evaluator)

        class FakePool:
            calls = 0

            def play(self, tasks):
                self.calls += 1
                return [
                    (
                        None,
                        {
                            "outcome": 1 if side else -1,
                            "fell": False,
                            "points": side,
                            "against": 1 - side,
                        },
                    )
                    for _, _, _, _, side in tasks
                ]

        ev.pool = FakePool()
        board = {"best": {m: {"player": m + "/step_000001"} for m in RUNS}}
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(benchmark, "STORE", Path(d)),
            patch.object(benchmark, "selector", return_value=None),
        ):
            ev.crossplay(board, False)
            ev.crossplay(board, False)
            rows = benchmark.read(Path(d) / "crossplay.json")
            self.assertEqual(len(rows), 3)
            self.assertEqual(ev.pool.calls, 3)
            for row in rows:
                self.assertEqual(
                    (row["wins"], row["losses"], row["score"]), (8, 8, 0.5)
                )
            ev.crossplay(board, True)
            final = benchmark.read(Path(d) / "crossplay_final.json")
            self.assertEqual(ev.pool.calls, 6)
            self.assertEqual(final[0]["bouts"], 64)
