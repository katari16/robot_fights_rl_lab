"""Reference integrity and offline strike review scheduling."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fighter.planner import strike_reviews
from fighter.planner.repertoire import LIMB, NAMES
from fighter.planner.strike_trials import candidate
from fighter.specialists import STRIKES, train
from fighter.specialists.retarget import SOURCES


class ReferenceTests(unittest.TestCase):
    def test_strikes_only(self):
        self.assertEqual(set(SOURCES), set(STRIKES))
        for skill, limb in zip(STRIKES, (2, 3, 4, 6), strict=True):
            self.assertNotIn(candidate(skill), NAMES)
            self.assertEqual(LIMB[candidate(skill).split("@")[0]], limb)
        for skill in ("forward", "step_back", "turn_left", "guard", "../left_punch"):
            with self.assertRaises(ValueError):
                train.reference(skill, 1, True)
        with self.assertRaises(ValueError):
            train.reference("left_punch", 1.3, True)

    def test_changed_reference_is_rejected(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(train, "RETARGETED", Path(folder)),
        ):
            path = Path(folder) / "right_knee.npz"
            q = np.zeros((20, 36))
            q[:, 3] = 1
            np.savez(path, qpos=q, fps=50)
            meta = {
                "frames": len(q),
                "speed_ratio": 0.5,
                "floor_overlap_m": 0.002,
                "support_drift_m": 0,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            (path.parent / "manifest.json").write_text(json.dumps({"right_knee": meta}))
            np.testing.assert_array_equal(train.reference("right_knee", 1, True)[0], q)
            q[-1, 8] = 0.4
            np.savez(path, qpos=q, fps=50)
            with self.assertRaises(ValueError):
                train.reference("right_knee", 1, True)

    def test_review_waits_for_slowest_actor_and_runs_once(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(strike_reviews, "ROOT", Path(folder)),
            patch.object(strike_reviews.subprocess, "run") as call,
        ):

            def complete(cmd, **kwargs):
                path = Path(cmd[3])
                path.mkdir()
                (path / "summary.json").write_text(
                    json.dumps({"actors": {}, "checks": {}})
                )

            call.side_effect = complete
            records = {s: {"iteration": 2100, "complete": False} for s in STRIKES}
            records["right_knee"]["iteration"] = 1800
            strike_reviews.review(records, 2000)
            call.assert_not_called()
            records["right_knee"]["iteration"] = 2000
            for _ in range(2):
                strike_reviews.review(records, 2000)
            call.assert_called_once()
            self.assertEqual(
                json.loads((Path(folder) / "latest.json").read_text())["folder"],
                "002000",
            )
