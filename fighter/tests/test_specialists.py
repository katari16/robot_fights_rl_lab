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
from fighter.specialists.controller import Handoff, assisted_target
from fighter.specialists.evaluate import paired, panel, rank
from fighter.specialists.impact import OBJECTIVE, ImpactEnv, Strike, cases
from fighter.specialists.mirror import mirrored, reflect
from fighter.specialists.residual import BOUND, pad_bonus, residual_action
from fighter.specialists.train import reference, rotation_error
from fighter.specialists.validation import compare, starts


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

    def test_mirrored_reference_is_reversible_and_within_mode15_limits(self):
        for tempo in (1, 1.3, 1.5):
            left = reference("left_punch", tempo)[0]
            right = mirrored(tempo)
            np.testing.assert_array_equal(reflect(right), left)
            np.testing.assert_array_equal(right[:, 29], left[:, 22])
            np.testing.assert_array_equal(right[:, 30], -left[:, 23])

    def test_assistance_is_limited_to_the_selected_limb(self):
        actor = self.actor
        actor.goals = np.full((1, 680), 0.1)
        base = np.linspace(-1, 1, 29)
        for skill, limb in (
            ("left_punch", slice(15, 22)),
            ("right_punch", slice(22, 29)),
            ("right_kick", slice(6, 12)),
        ):
            actor.skill = skill
            expected = base.copy()
            expected[limb] += 0.35 * 0.5 * 0.2
            target = actor.q0 + 0.3
            np.testing.assert_allclose(
                assisted_target(actor, 0, base, target, 0.5), expected
            )
            np.testing.assert_array_equal(
                assisted_target(actor, 0, base, target, 0), base
            )

    def test_selection_rejects_missed_trials(self):
        data = {
            "trials": 6,
            "passed": 5,
            "pad_passes": 4,
            "median_touch_s": 1.1,
            "mean_rmse": 0.1,
        }
        rows = [
            {
                "seed": s,
                "gap_m": d,
                "stance": g,
                "side": i,
                "stable": True,
                "defender_upright": True,
                "first_s": 1.1,
                "peak_n": 25,
                "forward_ns": 1.2,
            }
            for s, d, g, i in cases()
        ]
        report = {
            "summary": {"actor": data},
            "objective": OBJECTIVE,
            "opponent": {"matches": rows},
        }
        self.assertIsNone(rank(report))
        data["passed"] = 6
        first = rank(report)
        self.assertIsNotNone(first)
        data["median_touch_s"] = 0.5
        self.assertEqual(rank(report), first)
        rows[0]["forward_ns"] = 0.6
        self.assertGreater(rank(report), first)
        rows[0]["stable"] = False
        self.assertIsNone(rank(report))
        rows.pop()
        self.assertIsNone(rank(report))


class ContactTests(unittest.TestCase):
    def test_force_direction_simultaneous_contacts_and_window(self):
        pose = np.zeros(72)
        pose[36] = 0.6
        for side in (0, 1):
            strike = Strike("left_punch", 0)
            limb = f"g1_{side}/left_hand_collision"
            body = f"g1_{1 - side}/torso_collision_cad"
            sign = 1 - 2 * side
            contacts = [
                {"geoms": [limb, body], "force_on_second_n": [sign * 60, 5, 0]},
                {"geoms": [body, limb], "force_on_second_n": [-sign * 40, 5, 0]},
                {
                    "geoms": [limb.replace("left", "right"), body],
                    "force_on_second_n": [999, 0, 0],
                },
                {
                    "geoms": [limb, body.replace("torso", "shoulder")],
                    "force_on_second_n": [999, 0, 0],
                },
            ]
            strike.observe(side, 0.5, 0.005, contacts, pose, False)
            self.assertIsNone(strike.first)
            for tick in range(50):
                strike.observe(side, 1 + tick * 0.005, 0.005, contacts, pose, True)
            self.assertAlmostEqual(strike.forward, 10.0)
            self.assertAlmostEqual(strike.peak, 100.0)
            self.assertAlmostEqual(strike.seconds, 0.1)

    def test_contacts_do_not_change_referee_or_base_physics(self):
        from fighter.league.arena import bout, constant, make_arena

        env, baseline = ImpactEnv(), make_arena()
        args = constant("left_punch"), "hold", 0, 1_750_000_005, 0, 0.0, 5
        env.separation = baseline.separation = (0.55, 0.55)
        original, expected = bout(baseline, *args)
        rollout, actual = bout(env, *args)
        self.assertEqual({k: actual[k] for k in expected}, expected)
        self.assertGreater(actual["delivered"][0]["forward_ns"], 0)
        self.assertEqual(actual["received"], [])
        self.assertAlmostEqual(
            sum(r[2] for r in rollout), env.world.margin(0) + actual["outcome"]
        )
        self.assertNotEqual(sum(r[2] for r in rollout), sum(r[2] for r in original))
        self.assertAlmostEqual(env.world.margin(1), -env.world.margin(0))
        env.reset()
        self.assertEqual(env.world.strikes, [[], []])

    def test_reference_corrections_are_bounded_and_passive_drift_gets_no_bonus(self):
        import torch

        scale = np.linspace(0.075, 0.55, 29)
        goal = np.ones(686)
        action = residual_action(np.linspace(-100, 100, 29), goal, scale)
        self.assertTrue((abs(action * scale - goal[:29]) <= BOUND * scale + 1e-6).all())
        before = torch.ones(3)
        mass = torch.tensor([0.6, 0.8, 1.0])
        after = (
            before * torch.exp(-0.036 / mass) + torch.tensor([0.0, 0.5, 0.5])
        ).requires_grad_()
        local = torch.zeros(3, 3)
        local[2, 0] = 1.0
        reward = pad_bonus(before, after, mass, local, 0, torch.ones(3) * 0.1)
        self.assertAlmostEqual(reward[0].item(), 0.0)
        self.assertGreater(reward[1].item(), 0.0)
        self.assertAlmostEqual(reward[2].item(), 0.0)
        reward.sum().backward()
        self.assertTrue(torch.isfinite(after.grad).all())

    def test_holdout_opponent_seeds_are_disjoint(self):
        self.assertEqual(len(set(cases())), 12)
        self.assertEqual(len(set(cases(True))), 24)
        self.assertFalse({x[0] for x in cases()} & {x[0] for x in cases(True)})
        self.assertEqual(len(set(starts())), 24)
        self.assertFalse(
            {x[0] for x in starts()} & {x[0] for x in cases() + cases(True)}
        )

    def test_paired_estimate_counts_misses_and_clusters_sides(self):
        miss = {
            "stable": True,
            "defender_upright": True,
            "first_s": None,
            "forward_ns": 0.0,
            "peak_n": 0.0,
        }
        hit = dict(miss, first_s=1.0, forward_ns=4.0, peak_n=90.0)
        rows = [
            {"control": miss, "challenger": hit if side else miss}
            for *_, side in starts()
        ]
        result = compare(rows)
        self.assertEqual(result["summary"]["challenger"]["hits"], 12)
        self.assertEqual(result["summary"]["challenger"]["mean_peak_n"], 45.0)
        self.assertEqual(result["bootstrap_95_ns"], [2.0, 2.0])
        self.assertEqual(result["delta_ns"], 2.0)


class SupervisorTests(unittest.TestCase):
    def test_published_move_counts_expose_a_repeated_action(self):
        from fighter.specialists.publish import development

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "manifest.json").write_text(
                json.dumps({"league": {"actions": ["hold", "guard", "left_punch"]}})
            )
            report = {
                "summary": {"wins": 1},
                "matches": [{"actions": [2, 2]}, {"actions": [2]}],
            }
            path = folder / "dev_000025.json"
            path.write_text(json.dumps(report))
            self.assertEqual(development(path), {"wins": 1, "moves": {"left_punch": 3}})

    def test_assistance_shares_one_gpu_trainer_per_skill(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(manage, "STORE", Path(tmp)),
        ):
            for flag in ("impact", "assisted"):
                (Path(tmp) / (flag + ".enabled")).touch()
            jobs = list(manage.experiments())
            for skill in SKILLS:
                shared = Path(tmp) / ("impact_" + skill)
                modes = [
                    train
                    for name, motion, train, _ in jobs
                    if manage.training_run(name, motion) == shared
                ]
                self.assertEqual(len(modes), 2)
                self.assertIn(None, modes)
                self.assertEqual(sum(m is not None for m in modes), 1)

    def test_selectors_cannot_use_an_incomplete_or_failed_panel(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(selector, "STORE", Path(tmp)),
        ):
            self.assertIsNone(selector.candidates())
            self.assertIsNone(selector.tempo_manifest())
            folder = Path(tmp) / "tempo"
            folder.mkdir()
            score = {
                "trials": 6,
                "passed": 6,
                "pad_passes": 4,
                "median_touch_s": 1.0,
                "mean_rmse": 0.1,
            }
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
