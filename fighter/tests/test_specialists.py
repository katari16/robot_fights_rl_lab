"""Specialist reference, control boundary, physical pairing and restart checks."""

import json
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

import numpy as np

from fighter.controller import Controller
from fighter.league.balance_env import BalanceWorld
from fighter.model import nominal
from fighter.specialists import SKILLS, manage, selector
from fighter.specialists.controller import Handoff
from fighter.specialists.evaluate import paired, panel, rank
from fighter.specialists.train import reference, rotation_error


class RotationTests(unittest.TestCase):
    def test_shortest_arc_and_finite_gradients_at_identity(self):
        import torch
        from scipy.spatial.transform import Rotation

        rng = np.random.default_rng(42)
        a = Rotation.random(32, random_state=rng)
        b = Rotation.random(32, random_state=rng)
        expected = (a * b.inv()).as_rotvec()
        q = torch.tensor(a.as_quat()[:, [3, 0, 1, 2]], requires_grad=True)
        r = torch.tensor(b.as_quat()[:, [3, 0, 1, 2]])
        out = rotation_error(q, r)
        np.testing.assert_allclose(out.detach().numpy(), expected, atol=1e-10)
        same = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]], requires_grad=True
        )
        exact = rotation_error(same, same.detach().flip(0))
        loss = exact.square().sum() + out.square().sum()
        loss.backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        self.assertTrue(torch.isfinite(same.grad).all())
        self.assertEqual(float(exact.detach().abs().max()), 0)


class NominalActor:
    skill = "left_punch"
    q0 = nominal()[7:]
    scale = np.ones(29)
    reference: ClassVar = {"tempo": 1.3}
    frames = 153
    torso = np.tile([1, 0, 0, 0], (frames, 1))

    def action(self, obs, frame, anchor):
        self.obs = obs
        self.anchor = anchor
        return np.zeros(29)


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = BalanceWorld()

    def setUp(self):
        self.actor = NominalActor()
        self.c = Handoff(
            self.world.controllers[0].policy,
            self.world.clips,
            self.actor,
            lambda: np.eye(3),
        )
        self.q = nominal()
        self.v = np.zeros(35)

    def test_idle_uses_exact_base_and_recurrent_cache_survives(self):
        c, q, v = self.c, self.q, self.v
        base = Controller(c.policy, c.library)
        for ctrl in (c, base):
            self.assertTrue(ctrl.start("hold", q))
        np.testing.assert_array_equal(c.step(q, v, v), base.step(q, v, v))
        self.assertTrue(c.start(self.actor.skill, q))
        self.assertFalse(c.start("guard", q))
        initial = q.copy()
        for _ in range(self.actor.frames):
            c.step(q, v, v)
            base.step(q, v, v)
        np.testing.assert_array_equal(q, initial)
        self.assertTrue(c.returned and not c.aborted and not c.busy)
        self.assertEqual(self.actor.obs.shape, (930,))
        np.testing.assert_array_equal(self.actor.anchor, [1, 0, 0, 1, 0, 0])
        for name in c.cache:
            np.testing.assert_array_equal(c.cache[name], base.cache[name])
        self.assertTrue(c.start("guard", q))

    def test_abort_reduces_authority_even_during_entry(self):
        c, q, v = self.c, self.q, self.v
        c.start(self.actor.skill, q)
        c.step(q, v, v)
        q[2] = 0.4
        for _ in range(c.BLEND):
            prev = c.alpha
            c.step(q, v, v)
            self.assertLessEqual(c.alpha, prev)
        self.assertTrue(c.aborted and not c.returned and not c.busy)
        self.assertEqual(c.alpha, 0)

    def test_idle_actor_cannot_pass_by_recovering_after_failure(self):
        trace = []
        case = panel(self.actor.skill)[0]
        row = paired(self.world, self.actor, case, trace)
        self.assertEqual(len(trace), 290)
        self.assertTrue(row["base"]["passed"])
        self.assertFalse(row["actor"]["passed"])
        self.assertGreater(row["base"]["limb_ns"], 0.1)
        self.assertEqual(row["actor"]["limb_ns"], 0.0)
        np.testing.assert_array_equal(
            self.world.motors.delay[:29], self.world.motors.delay[29:]
        )

    def test_retime_and_panels(self):
        dev, final = set(), set()
        for name in SKILLS:
            orig, sha = reference(name, 1)
            short, sig = reference(name, 1.3)
            self.assertEqual(sha, sig)
            self.assertLess(len(short), len(orig))
            np.testing.assert_allclose(short[[0, -1]], orig[[0, -1]], atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(short[:, 3:7], axis=1), 1)
            dev.update(c.seed for c in panel(name))
            final.update(c.seed for c in panel(name, True))
        self.assertEqual((len(dev), len(final)), (18, 72))
        self.assertFalse(dev & final)
        with self.assertRaises(ValueError):
            reference("left_punch", 2)

    def test_selection_rejects_missed_trials(self):
        data = {"trials": 6, "passed": 5, "median_touch_s": 1.1, "mean_rmse": 0.1}
        report = {"summary": {"actor": data}}
        self.assertIsNone(rank(report))
        data["passed"] = 6
        self.assertEqual(rank(report), (1.1, 0.1))


class SupervisorTests(unittest.TestCase):
    def test_selectors_cannot_use_an_incomplete_or_failed_panel(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(selector, "STORE", Path(tmp)),
        ):
            self.assertIsNone(selector.candidates())
            self.assertIsNone(selector.tempo_manifest())
            folder = Path(tmp) / "tempo"
            folder.mkdir()
            score = {"trials": 6, "passed": 6, "median_touch_s": 1.0, "mean_rmse": 0.1}
            for name, tempo in selector.TEMPOS.items():
                matches = [{"case": {"seed": c.seed}} for c in panel(name)]
                report = {
                    "version": 1,
                    "tempo": tempo,
                    "skill": name,
                    "matches": matches,
                    "summary": {"actor": score},
                }
                path = folder / f"{name}_{tempo:.2f}.json"
                path.write_text(json.dumps(report))
            self.assertEqual(selector.tempo_manifest()["tempos"], selector.TEMPOS)
            score["passed"] = 5
            path.write_text(json.dumps(report))
            self.assertIsNone(selector.tempo_manifest())

    def test_timing_experiment_does_not_change_base_clips(self):
        arena = selector.retimed_arena()
        from fighter.model import library

        original = library()
        for skill in SKILLS:
            short = arena.world.clips[skill]["joint_pos"]
            self.assertLess(len(short), len(original[skill]["joint_pos"]))
            for c in arena.world.controllers:
                self.assertIs(c.library[skill]["joint_pos"], short)

    def test_stop_deadline_retries_and_resume(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(manage, "session", return_value=False),
            patch.object(manage, "launch") as launch,
        ):
            store = Path(tmp) / "specialist"
            store.mkdir()
            window = store / "window.json"
            with (
                patch.object(manage, "STORE", store),
                patch.object(manage.time, "time", return_value=100),
            ):
                window.write_text('{"until":99}')
                manage.check()
                launch.assert_not_called()
                window.write_text('{"until":7200}')
                (store / "STOP").touch()
                manage.check()
                launch.assert_not_called()
                (store / "STOP").unlink()
                for _ in range(5):
                    manage.check()
                self.assertEqual(launch.call_count, 3 * len(SKILLS))
                path = store / SKILLS[0]
                path.mkdir()
                (path / "progress.json").write_text(json.dumps({"iteration": 1000}))
                manage.check()
                self.assertEqual(launch.call_count, 3 * len(SKILLS) + 1)
                (path / "progress.json").write_text(
                    json.dumps({"iteration": 2000, "complete": True})
                )
                manage.check()
                self.assertEqual(launch.call_count, 3 * len(SKILLS) + 1)


if __name__ == "__main__":
    unittest.main()
