"""Integration check: live mjlab steps must not call the CPU physics solver."""

import os
import unittest
from unittest.mock import patch

import numpy as np

from fighter.world import World


@unittest.skipUnless(
    os.environ.get("RUN_MJLAB_TESTS") == "1", "requires mjlab and a CUDA GPU"
)
class MjlabTests(unittest.TestCase):
    def test_device_integrates_and_host_is_only_a_mirror(self):
        world = World(robot_model="boxing", backend="mjlab")
        world.reset(0.65)
        before = world.data.qpos.copy()
        with (
            patch("mujoco.mj_step", side_effect=AssertionError("CPU physics used")),
            patch(
                "mujoco.mj_forward", side_effect=AssertionError("CPU forces recomputed")
            ),
        ):
            for _ in range(10):
                world.step()
        self.assertAlmostEqual(float(world.data.time), 0.2, places=5)
        self.assertFalse(np.array_equal(before, world.data.qpos))
        np.testing.assert_array_equal(
            world.data.qpos, world.physics.sim.wp_data.qpos.numpy()[0]
        )
        self.assertTrue(all(world.upright(i) for i in range(2)))
        # Reset must clear all state on the device as well as on the host.
        world.reset(0.65)
        self.assertEqual(world.data.time, 0)
        self.assertEqual(world.score.tolist(), [0, 0])
        self.assertIsNone(world.last_contact)


if __name__ == "__main__":
    unittest.main()
