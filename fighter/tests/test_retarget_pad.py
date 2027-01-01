"""Run in the pinned SuperMimic virtualenv after building the four references."""

import unittest
from importlib.util import find_spec

import mujoco as mj
import numpy as np

from fighter.specialists import STRIKES
from fighter.specialists.train import pad_spec, prepare, reference


@unittest.skipUnless(
    find_spec("supermimic") and find_spec("mjlab"), "requires the training environment"
)
class PadGeometryTests(unittest.TestCase):
    def test_strikes_reach_pad_and_idling_is_clear(self):
        import tempfile
        from pathlib import Path

        from mjlab.entity import EntityCfg
        from mjlab.scene import Scene, SceneCfg
        from mjlab.terrains import TerrainEntityCfg

        from fighter.specialists.pad_robot import config, install

        install()
        wanted = (
            "left_hand_collision",
            "right_hand_collision",
            "right_foot_collision_cad",
            "right_shin_collision_cad",
        )
        for skill, expected in zip(STRIKES, wanted, strict=True):
            with self.subTest(skill=skill), tempfile.TemporaryDirectory() as folder:
                q, _ = reference(skill, 1, True)
                info = prepare(skill, 1, Path(folder), True)
                pad = EntityCfg(
                    spec_fn=lambda size=info["pad"]: pad_spec(boxing=True, size=size)
                )
                scene = Scene(
                    SceneCfg(
                        entities={"robot": config(), "box": pad},
                        terrain=TerrainEntityCfg(terrain_type="plane"),
                        num_envs=1,
                    ),
                    device="cpu",
                )
                model = scene.spec.compile()
                self.assertEqual(model.nq, 43)
                data = mj.MjData(model)
                touch = {}
                # Freeze the pad at its initial position only in this geometric
                # reach test. The mjlab training scene has a free joint.
                data.qpos[36:] = [*info["center"], 1, 0, 0, 0]
                for i, row in enumerate(q):
                    data.qpos[:36] = row
                    mj.mj_fwdPosition(model, data)
                    for ct in data.contact:
                        a, b = sorted(model.geom(int(g)).name for g in ct.geom)
                        if a == "box/box_geom":
                            touch.setdefault(b, []).append(i)
                self.assertIn("robot/" + expected, touch)
                for name, times in touch.items():
                    self.assertGreater(min(times), 0)
                    self.assertLess(max(times), len(q) - 1)
                    self.assertTrue(
                        name.endswith(("_collision_cad", "_hand_collision"))
                    )
                    if skill == "right_knee":
                        self.assertFalse(name.endswith("hand_collision"))
                np.testing.assert_array_equal(
                    model.geom("box/box_geom").size, info["pad"]
                )
