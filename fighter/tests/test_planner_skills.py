"""Independent skill screening and recurring experiment lifecycle."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fighter.planner import skill_loop as loop
from fighter.planner import skill_search as search
from fighter.planner.boxing import DATA


class SkillTests(unittest.TestCase):
    def test_matched_opposition(self):
        for skill in search.SKILLS:
            cases = search.cases(skill, 192, 50)
            for name, vec in cases.items():
                if name != "side":
                    np.testing.assert_array_equal(vec[::2], vec[1::2])
            self.assertEqual(set(cases["side"]), {0, 1})
            np.testing.assert_array_equal(np.bincount(cases["rival"]), np.full(6, 32))
            self.assertFalse(
                np.array_equal(cases["delays"], search.cases(skill, 192, 51)["delays"])
            )

    def test_require_margin_recovery_and_fresh_gain(self):
        metrics = np.zeros((3, 192, len(search.COLUMNS)))
        metrics[:, :, 4] = 1
        metrics[:, :, 2] = np.arange(3)[:, None]
        self.assertTrue(search.compare(metrics, 1)["eligible"])
        for column, value in ((1, 1), (3, 2), (4, 0), (5, 1.01), (6, 0.021), (7, 0.05)):
            changed = metrics.copy()
            changed[-1, :, column] = value
            self.assertFalse(search.compare(changed, 1)["eligible"])
        metrics[1, :, 2] = 2
        self.assertFalse(search.compare(metrics, 1)["eligible"])

    def test_combination_and_knee_regressions(self):
        base = json.loads((DATA / "combat_revised.json").read_text())
        self.assertEqual(search.regressions("right_hook", base, base), [])
        changed = copy.deepcopy(base)
        changed["groups"]["right_knee"]["limit_rad"] = 0.021
        changed["groups"]["six_punch"]["clean"] -= 1
        self.assertEqual(
            search.regressions("right_hook", changed, base), ["right_knee", "six_punch"]
        )

    def test_restart_and_parent_selection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            f = loop.next_cycle(root)
            self.assertEqual(f, loop.next_cycle(root))
            cfg = loop.read(f / "plan.json")
            failed = {**cfg, "accepted": False, "candidate": [-1]}
            (f / "result.json").write_text(json.dumps(failed))
            self.assertEqual(loop.next_cycle(root).name, "000002")
            self.assertIsNone(loop.plan(7, [failed])["parent"])
            self.assertNotEqual(loop.plan(7, [failed])["scale"], cfg["scale"])
            passed = {
                **cfg,
                "accepted": True,
                "candidate": [1],
                "match_score": {"greedy": 0.62, "sample": 0.5},
            }
            self.assertEqual(loop.plan(13, [passed, failed])["parent"], [1])
            self.assertIsNone(loop.plan(14, [passed, failed])["parent"])

    def test_physical_admission_is_not_match_improvement(self):
        r = loop.read(DATA / "skill_loop/000004/result.json")
        self.assertTrue(r["accepted"])
        self.assertIsNone(loop.parent_for([r]))
        improved = {**r, "match_score": {"greedy": 0.75, "sample": 0.51}}
        regression = {**r, "match_score": {"greedy": 0.85, "sample": 0.48}}
        self.assertIs(loop.parent_for([r, improved, regression]), improved)

    def test_rejected_clips_only_guide_exploration(self):
        r = {
            **loop.plan(1, []),
            "accepted": False,
            "candidate": [0.1, 0, 0, 0, 0, 1],
            "changes": [{"delta_ns": 0.2}],
            "rows": [{"passed": 30}, {"passed": 31}],
        }
        local = loop.plan(7, [r])
        self.assertEqual(local["center"], r["candidate"])
        self.assertIsNone(local["parent"])
        self.assertIsNone(loop.plan(13, [r, r])["center"])
        for name in ("left_side_kick", "right_knee"):
            values = np.array(search.proposals(name, None, 15, 1, 0.28, support=True))
            self.assertTrue(
                (values[:, 1] >= (0.015 if name == "left_side_kick" else -0.05)).all()
            )

    def test_support_pitch_preserves_guard_and_summed_pitch(self):
        old = loop.plan(6, [])
        self.assertFalse(old["pitch"])
        self.assertTrue(loop.plan(12, [{**old, "accepted": False}])["pitch"])
        for center in (None, [0] * 5 + [1], [0] * 5 + [1, -0.025]):
            grid = search.proposals(
                "right_side_kick", center, 15, 41, 0.12, support=True, pitch=True
            )
            self.assertEqual(np.shape(grid), (15, 7))
            self.assertTrue(all(-0.06 <= p[6] <= 0.10 for p in grid))
        for name, joints in (
            ("right_side_kick", [7, 10, 11]),
            ("left_side_kick", [13, 16, 17]),
        ):
            original, changed = search.trajectories(name, [grid[0][:6], grid[0]])
            np.testing.assert_array_equal(original[[0, -1]], changed[[0, -1]])
            np.testing.assert_allclose(
                original[:, joints].sum(1), changed[:, joints].sum(1), atol=1e-6
            )
            self.assertGreater(np.max(abs(original - changed)), 0.01)

    def test_pause_prevents_launch(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "STOP").touch()
            with patch.object(search, "ROOT", root), patch.object(loop, "ROOT", root):
                loop.once(None)
                self.assertEqual(loop.read(root / "status.json")["state"], "paused")
                self.assertFalse(list(root.glob("*/plan.json")))

    def test_compact_archive_reproduces_admitted_hook(self):
        base = loop.read(DATA / "combat_revised.json")
        digest = loop.read(DATA / "skill_loop/000004/config.json")["motion_sha256"]
        with tempfile.TemporaryDirectory() as d, patch.object(search, "ROOT", Path(d)):
            motion, report = search.validated_motion(4, base, expected_digest=digest)
            self.assertEqual(list(motion), ["left_hook"])
            self.assertEqual(report["motion_sha256"], digest)
            with self.assertRaises(ValueError):
                search.validated_motion(4, base, expected_digest="wrong")
            with self.assertRaises(FileNotFoundError):
                search.validated_motion(4, base)

    def test_local_raw_hash_must_match(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "screen.json").write_text('{"raw_sha256":"invalid"}')
            (root / "screen.npz").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                search.verified_stage(root, "screen")
