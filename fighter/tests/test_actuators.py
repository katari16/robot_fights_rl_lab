"""Physical actuator behavior: delay, braking and zero/overspeed limits."""

import unittest
import numpy as np
from fighter.actuators import AgileMotors, torque_bounds
from fighter.model import build_spec


class ActuatorTests(unittest.TestCase):
    def test_four_quadrants_and_overspeed_braking(self):
        velocity = np.array([-100, -32, -16, 0, 16, 32, 100.0])
        low, high = torque_bounds(velocity, 88, 32, 180)
        np.testing.assert_allclose(high, [88, 88, 88, 88, 88, 0, -88])
        np.testing.assert_allclose(low, [88, 0, -88, -88, -88, -88, -88])
        np.testing.assert_allclose(low, -high[::-1])

    def test_delay_is_in_physics_steps_and_reset_clears_history(self):
        model = build_spec("benchmark").compile()
        motors = AgileMotors(model)
        qpos, qvel = np.zeros(model.nq), np.zeros(model.nv)
        for delay in range(5):
            motors.reset(delay=delay)
            np.testing.assert_array_equal(
                motors.compute(np.zeros(model.nu), qpos, qvel), 0
            )
            for step in range(6):
                torque = motors.compute(np.full(model.nu, 0.01), qpos, qvel)
                self.assertAlmostEqual(
                    torque[0], motors.kp[0] * 0.01 if step >= delay else 0
                )
                # AGILE's original arm group has zero delay.
                self.assertAlmostEqual(torque[15], motors.kp[15] * 0.01)
            motors.reset(delay=delay)
            # First command after reset fills the empty buffer.
            self.assertAlmostEqual(
                motors.compute(np.full(model.nu, 0.02), qpos, qvel)[0],
                motors.kp[0] * 0.02,
            )


if __name__ == "__main__":
    unittest.main()
