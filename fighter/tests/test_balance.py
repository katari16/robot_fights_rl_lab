"""Physical and statistical checks for the contact residual."""

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from fighter.controller import Controller
from fighter.league import balance, balance_ablation, balance_transfer, manage, publish
from fighter.league.balance_env import (
    DOFS,
    MAX_RAD,
    SHAPE,
    TICKS,
    ZERO,
    BalanceWorld,
    scenario,
)


class PhysicalContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = BalanceWorld()

    def test_zero_matches_frozen_controller_and_all_delays_match(self):
        w = self.world
        case = scenario(101, "left_punch", "front")
        w.begin(case, (ZERO, ZERO))
        np.testing.assert_array_equal(w.motors.delay[:29], w.motors.delay[29:])
        base = Controller(w.controllers[0].policy, w.clips)
        base.start(case.skill, w.data.qpos[:36])
        for _ in range(5):
            expected = base.step(w.data.qpos[:36], w.data.qvel[:35], w.data.qacc[:35])
            w.step()
            np.testing.assert_array_equal(expected, w.last_targets[:29])

    def test_feedback_has_no_object_input_and_resets(self):
        c = self.world.controllers[0]
        c.weights = np.ones(SHAPE)
        q, v = np.zeros(36), np.zeros(35)
        for yaw in (0, 0.9):
            c.reset()
            q[3:7] = Rotation.from_euler("xyz", [0.2, 0.15, yaw]).as_quat()[
                [3, 0, 1, 2]
            ]
            v[3:5] = [1.0, 2.0]
            for _ in range(10):
                out = c.feedback(q, v)
            self.assertTrue((abs(out[DOFS]) <= MAX_RAD).all())
            np.testing.assert_allclose(out[DOFS[:, :2]], out[DOFS[:, :2] + 6])
            self.assertEqual(np.count_nonzero(out), 10)
            if yaw == 0:
                first = out
                q[:3], q[7:], v[6:] = 3, 10, 2
            else:
                np.testing.assert_allclose(first, out)
        c.reset()
        np.testing.assert_array_equal(c.lean, 0)
        np.testing.assert_array_equal(c.correction, 0)

    def test_measured_contact_and_unloaded_control(self):
        w = self.world
        for mode, skill, link in [
            ("moving", "guard", None),
            ("resistance", "left_punch", "left_hand_collision"),
            ("resistance", "right_punch", "right_hand_collision"),
            ("resistance", "right_kick", "right_foot_collision_cad"),
            ("clean", "guard", None),
        ]:
            with self.subTest(mode=mode, skill=skill):
                c = scenario(317, skill, "front", mode=mode)
                frames = []
                rows = w.trial(c, (ZERO, ZERO), record=frames)
                self.assertEqual(len(frames), TICKS)
                for i, r in enumerate(rows):
                    self.assertTrue(r["valid"], r)
                    self.assertEqual(r["contact"], mode != "clean")
                    self.assertEqual(r["first_tick"] > 0, mode != "clean")
                    self.assertEqual(r["contact_s"] > 0, mode != "clean")
                    self.assertEqual(r["impulse_ns"] > 0.1, mode != "clean")
                    if link:
                        self.assertIn(link, r["first_link_ticks"])
                        self.assertGreater(np.ptp(np.asarray(frames)[:, 72 + i]), 0.001)
                    if mode == "clean":
                        self.assertEqual(r["first_link_ticks"], {})
                        self.assertEqual(w.model.jnt_stiffness[w.rails[i]], 0)
                        self.assertEqual(w.model.dof_damping[w.rail_dofs[i]], 0)

    def test_reject_invalid_weights(self):
        w = self.world
        for bad in [np.ones((2, 3)), np.full(SHAPE, np.nan)]:
            with self.assertRaises(ValueError):
                w.begin(scenario(122, "guard", "left"), (ZERO, bad))


class LearningTests(unittest.TestCase):
    def test_bad_training_pair_is_replaced_together_and_retries_are_bounded(self):
        task = balance.tasks(12, ZERO, 16)[1][0]
        case, pair, flip = task
        with patch.object(
            balance, "play", side_effect=[FloatingPointError(), [1, 2]]
        ) as play:
            self.assertEqual(balance.training_pair(task), ([1, 2], 1))
            retry, params, order = play.call_args.args[0]
            self.assertIs(params, pair)
            self.assertEqual(order, flip)
            self.assertEqual(retry.seed, case.seed + 256)
            self.assertEqual((retry.skill, retry.mode), (case.skill, case.mode))
        with patch.object(balance, "play", side_effect=FloatingPointError()) as play:
            with self.assertRaises(FloatingPointError):
                balance.training_pair(task)
            self.assertEqual(play.call_count, 3)

    def test_disjoint_cases_and_paired_perturbations(self):
        noise, jobs = balance.tasks(12, ZERO, 16)
        self.assertEqual(len(jobs), len(noise))
        self.assertEqual(
            {c.mode for c, _, _ in jobs}, {"clean", "moving", "resistance"}
        )
        for _, (plus, minus), _ in jobs:
            np.testing.assert_allclose(plus, -minus)
        dev = {c.seed for c in balance.panel(balance.DEV, 2)}
        final = {c.seed for c in balance.panel(balance.TEST, 6)}
        replication = {c.seed for c in balance.panel(balance.REPLICATION, 3)}
        self.assertEqual(len(replication), 111)
        self.assertTrue(replication.isdisjoint(dev | final))
        self.assertEqual((len(dev), len(final)), (74, 222))
        self.assertTrue(dev.isdisjoint(final))
        self.assertTrue({c.seed for c, _, _ in jobs}.isdisjoint(dev | final))
        with self.assertRaises(ValueError):
            balance.tasks(100000, ZERO, 16)

    def test_prefer_lower_cost(self):
        noise = np.ones((1, *SHAPE))
        pair = [{"cost": 0.1}, {"cost": 0.9}]
        a, _ = balance.update(ZERO, ZERO, noise, [pair], 0)
        b, _ = balance.update(ZERO, ZERO, noise, [pair[::-1]], 0)
        self.assertTrue((a > 0).all())
        np.testing.assert_allclose(a, -b)
        with self.assertRaises(ValueError):
            balance.update(ZERO, ZERO, noise, [[pair[0], {"cost": np.nan}]], 0)

    def test_two_robot_comparison_resamples_both_sides_together(self):
        cases = list(balance_transfer.scenarios())
        self.assertEqual(len(cases), 90)
        rows = [
            {
                "case": c,
                "base": {"success": False, "tilt_deg": 8.0, "drift_m": 0.1},
                "actor": {"success": c[-1] == 1, "tilt_deg": 7.0, "drift_m": 0.2},
            }
            for c in cases
        ]
        summary = balance_transfer.summarize(rows)
        self.assertEqual(summary["success_delta"]["interval95"], [0.5, 0.5])
        self.assertEqual(summary["actor"]["success"], 45)
        with self.assertRaises(ValueError):
            balance_transfer.summarize(rows[::-1])

    def test_parked_control_preserves_skills_and_delays(self):
        for case, _, _ in balance.tasks(12, ZERO, 16)[1]:
            control = balance_ablation.park(case)
            self.assertEqual(
                (control.seed, control.skill, control.direction),
                (case.seed, case.skill, case.direction),
            )
            self.assertEqual(
                (
                    control.mode,
                    control.gap,
                    control.speed,
                    control.damping,
                    control.stiffness,
                ),
                ("clean", 4.0, 0.0, 0.0, 0.0),
            )

    def test_independent_comparisons_keep_same_lane_and_controller(self):
        cases = list(balance.panel(balance.DEV, 1))[:2]
        pool = Mock()
        pool.map_async.return_value.get.return_value = [
            [i, i + 1] for i in range(0, 8, 2)
        ]
        weights = np.ones(SHAPE)
        rows = balance.independent_trials(pool, cases, weights)
        jobs = pool.map_async.call_args.args[1]
        for i, (case, (left, right), flip) in enumerate(jobs):
            self.assertEqual(case, cases[i // 2])
            self.assertFalse(flip)
            np.testing.assert_array_equal(left, right)
            np.testing.assert_array_equal(left, weights if i % 2 else ZERO)
        self.assertEqual(
            [(r["base"], r["actor"]) for r in rows], [(0, 2), (1, 3), (4, 6), (5, 7)]
        )

    def test_paired_statistics_and_promotion_rules(self):
        rows = []
        for c in balance.panel(balance.DEV, 1):
            base = {
                "passed": True,
                "valid": True,
                "contact": c.mode != "clean",
                "upright": True,
                "reached": True,
                "settled": True,
                "tilt_deg": 8.0,
                "drift_m": 0.32,
                "rmse": 0.1,
                "speed_ratio": 0.7,
                "saturation": 0.01,
                "cost": 1.0,
            }
            for lane in (0, 1):
                rows.append(
                    {
                        "case": asdict(c),
                        "lane": lane,
                        "base": base,
                        "actor": {**base, "cost": 0.625 if lane else 0.875},
                    }
                )
        result = balance.compare(rows)
        frozen = {"version": balance.VERSION, "step": 23, "matches": rows}
        equal = balance_ablation.compare_reference(frozen, rows, 23)
        self.assertEqual(equal["loaded"]["cost_delta"]["interval95"], [0.0, 0.0])
        with self.assertRaises(ValueError):
            balance_ablation.compare_reference(frozen, rows, 24)
        with self.assertRaises(ValueError):
            balance_ablation.compare_reference(frozen, rows[::-1], 23)
        report = publish.balance_report(
            {
                "balance": {"trials": 736},
                "balance_dev": {"step": 23, "summary": result},
                "balance_replication": {"step": 23, "summary": result},
                "balance_ablation": {"step": 23, "contact_minus_unloaded": equal},
                "balance_final": {"step": 40},
            }
        )
        output = "\n".join(report)
        self.assertIn("balance_ablation.json", output)
        self.assertIn("balance_replication.json", output)
        self.assertNotIn("balance_best.json", output)
        self.assertIn("remain unused", output)
        self.assertTrue(balance.eligible(result))
        self.assertEqual(result["loaded"]["cost_delta"]["interval95"], [-0.25, -0.25])
        for group, metric in (
            ("clean", "passed"),
            ("moving", "valid"),
            ("resistance", "reached"),
            ("moving", "settled"),
        ):
            actor = result[group]["actor"]
            actor[metric] -= 1
            self.assertFalse(balance.eligible(result))
            actor[metric] += 1
        result["loaded"]["cost_delta"]["interval95"][1] = 0.0
        self.assertFalse(balance.eligible(result))
        for bad in (rows[:-1], rows + rows[:2], rows[::-1]):
            with self.assertRaises(ValueError):
                balance.compare(bad)

    def test_stop_and_final_gate_are_local(self):
        with tempfile.TemporaryDirectory() as d:
            store = Path(d)
            with (
                patch.object(balance, "STORE", store),
                patch.object(balance, "OUT", store / "balance"),
                patch.object(balance, "BalanceWorld") as world,
                patch.object(manage, "STORE", store),
                patch.object(manage, "training_complete", return_value=True),
            ):
                (store / "STOP").touch()
                balance.train()
                world.assert_not_called()
                for name in ("final.json", "mjlab_final.json"):
                    (store / name).touch()
                self.assertTrue(manage.complete())
                (store / "balance.enabled").touch()
                self.assertFalse(manage.complete())
                (store / "balance/final.json").touch()
                self.assertTrue(manage.complete())
