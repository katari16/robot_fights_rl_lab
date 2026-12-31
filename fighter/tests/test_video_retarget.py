"""Check partial video fitting and the separate playable skill contract."""

from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np

from fighter.keyframes import SCENE
from fighter.model import nominal
from fighter.retarget_video import fit_frame, projection, retarget

ROOT = Path(__file__).resolve().parents[2]


class VideoRetargetTests(unittest.TestCase):
    def test_fit_matches_known_projected_landmarks_with_bounded_joints(self):
        model = mujoco.MjModel.from_xml_path(str(SCENE))
        data = mujoco.MjData(model)
        q = nominal()
        for side in ("left", "right"):
            q[model.jnt_qposadr[model.joint(f"{side}_shoulder_pitch_joint").id]] = -0.6
            q[model.jnt_qposadr[model.joint(f"{side}_elbow_joint").id]] = -0.5
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        names = [
            f"{s}_{j}_link"
            for s in ("right", "left")
            for j in ("shoulder_pitch", "hip_pitch", "elbow", "wrist_yaw")
        ]
        points = {
            n: (
                1000 * (data.xpos[model.body(n).id] @ projection(0.7, 0.65, 0).T)
                + [300, 1100]
            ).tolist()
            for n in names
        }
        fitted, report = fit_frame(model, data, {"time_s": 0, "points": points})
        self.assertLess(report["arm_rmse_px"], 3)
        self.assertTrue(np.isfinite(fitted).all())
        ids = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
        self.assertTrue(
            np.all(fitted[model.jnt_qposadr[ids]] >= model.jnt_range[ids, 0])
        )
        self.assertTrue(
            np.all(fitted[model.jnt_qposadr[ids]] <= model.jnt_range[ids, 1])
        )
        np.testing.assert_equal(fitted[:22], nominal()[:22])

    def test_wrong_source_clip_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "wrong.mp4"
            video.write_bytes(b"wrong source")
            with self.assertRaisesRegex(ValueError, "Video differs"):
                retarget(
                    ROOT / "fighter/video/rek1_guard.json", video, Path(tmp) / "out"
                )


if __name__ == "__main__":
    unittest.main()
