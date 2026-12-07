"""Integration check: live mjlab steps must not call the CPU physics solver."""

import os
import unittest
from unittest.mock import patch

import numpy as np
import mujoco
import mujoco_warp

from fighter.world import World


@unittest.skipUnless(
    os.environ.get("RUN_MJLAB_TESTS") == "1", "requires mjlab and a CUDA GPU"
)
class MjlabTests(unittest.TestCase):
    def test_agile_torques_run_at_every_gpu_substep(self):
        world = World(robot_model="boxing_agile", backend="mjlab")
        world.reset(0.55, motor_delay=4)
        with (
            patch("mujoco.mj_step", side_effect=AssertionError("CPU physics used")),
            patch.object(world.motors, "compute", wraps=world.motors.compute) as motor,
        ):
            for _ in range(50):
                world.step()
            self.assertEqual(motor.call_count, 200)
            world.command(0, "right_punch")
            for _ in range(250):
                world.step()
        self.assertTrue(all(world.upright(i) for i in range(2)))
        self.assertEqual(world.score.tolist(), [1, 0])
        np.testing.assert_allclose(
            world.data.qfrc_actuator[world.controlled_dofs], world.data.ctrl, atol=1e-5
        )
        self.assertLessEqual(world.peak_effort_ratio, 1.00001)

    def test_packed_readback_preserves_contacts_and_controller_state(self):
        world = World(robot_model="boxing", backend="mjlab")
        world.reset(0.65)
        full = mujoco.MjData(world.model)
        contact_samples = 0
        for tick in range(310):
            if tick == 50:
                world.command(0, "right_kick")
            world.step()
            if tick % 5:
                continue
            mujoco_warp.get_data_into(full, world.model, world.physics.sim.wp_data)
            for name in (
                "qpos",
                "qvel",
                "qacc",
                "xpos",
                "xquat",
                "qfrc_actuator",
                "efc_force",
                "geom_xpos",
                "geom_xmat",
            ):
                np.testing.assert_array_equal(
                    getattr(world.data, name), getattr(full, name), err_msg=name
                )
            self.assertEqual(full.ncon, world.data.ncon)
            for index in range(full.ncon):
                a, b = np.zeros(6), np.zeros(6)
                mujoco.mj_contactForce(world.model, world.data, index, a)
                mujoco.mj_contactForce(world.model, full, index, b)
                np.testing.assert_array_equal(a, b)
                names = [world.geom_names[g] for g in full.contact[index].geom]
                if any(n.startswith("g1_0/") for n in names) and any(
                    n.startswith("g1_1/") for n in names
                ):
                    contact_samples += int(a[0] > 10)
        self.assertGreater(contact_samples, 0)
        self.assertGreater(world.peak_contact_force, 100)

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
