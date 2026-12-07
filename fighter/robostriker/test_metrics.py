"""Checks for contact attribution and terminal evidence, without Isaac Sim."""

import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch
from metrics import RolloutMetrics


def fixture():
    scene = {}
    for i, name in enumerate(("robot_A", "robot_B")):
        root = torch.tensor([[float(i), 0.0, 0.76]])
        body = root[:, None].repeat(1, 3, 1)
        body[:, 0, 0] += 0.2 if i == 0 else -0.2
        data = NS(root_pos_w=root, root_quat_w=torch.tensor([[1., 0, 0, 0]] if i == 0 else [[0., 0, 0, 1]]),
                  projected_gravity_b=torch.tensor([[0., 0, -1]]), applied_torque=torch.zeros(1, 29),
                  body_pos_w=body, body_lin_vel_w=torch.zeros(1, 3, 3))
        scene[name] = NS(data=data, body_names=["left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link"])
        scene[f"contact_sensor_{name}_torso"] = NS(data=NS(force_matrix_w=torch.zeros(1, 1, 2, 3)))
    flags = {a: {"dones": {"falldone": torch.tensor([False]), "time_out": torch.tensor([False])}} for a in ("robot_A", "robot_B")}
    return NS(scene=scene, device="cpu", num_envs=1, step_dt=0.02, reset_buf=torch.tensor([False]), extras=flags)


class MetricsTest(unittest.TestCase):
    def test_idle_contact_is_not_a_punch(self):
        with tempfile.TemporaryDirectory() as d:
            env = fixture()
            env.scene["contact_sensor_robot_B_torso"].data.force_matrix_w.fill_(20)
            m = RolloutMetrics(env, Path(d))
            m.update(env)
            a = m.report()["agents"][0]
            self.assertEqual(a["attempts"], 0)
            self.assertIsNone(a["landing_rate"])
            self.assertEqual(a["engagement_rate"], 1)
            self.assertEqual(a["base_orientation_stability"], 1)

    def test_strike_is_attributed_to_attacker_and_cleared_on_reset(self):
        with tempfile.TemporaryDirectory() as d:
            env = fixture()
            m = RolloutMetrics(env, Path(d))
            env.scene["robot_A"].data.body_lin_vel_w[:, 0, 0] = 1.0
            m.update(env)
            env.scene["contact_sensor_robot_B_torso"].data.force_matrix_w[:, 0, 0, 0] = 11
            m.update(env)
            env.scene["robot_A"].data.body_lin_vel_w[:, 0, 0] = -1.0
            env.reset_buf[:] = True
            env.extras["robot_B"]["dones"]["falldone"][:] = True
            m.update(env)
            report = m.report()
            self.assertEqual(report["agents"][0]["attempts"], 1)
            self.assertEqual(report["agents"][0]["landed_attempts"], 1)
            self.assertEqual(report["agents"][1]["landed_attempts"], 0)
            self.assertEqual(report["outcomes_A"], {"win": 1, "draw": 0, "loss": 0})
            self.assertFalse(m.active.any())
            self.assertEqual(m.bouts[0]["steps"], 3)

    def test_unrelated_contact_cannot_credit_a_strike(self):
        with tempfile.TemporaryDirectory() as d:
            env = fixture()
            m = RolloutMetrics(env, Path(d))
            env.scene["robot_A"].data.body_lin_vel_w[:, 0, 0] = 1.0
            # B's attack on A cannot count as A's attack on B.
            env.scene["contact_sensor_robot_A_torso"].data.force_matrix_w.fill_(100)
            m.update(env)
            env.scene["robot_A"].data.body_lin_vel_w[:, 0, 0] = -1.0
            m.update(env)
            self.assertEqual(m.report()["agents"][0]["landed_attempts"], 0)


if __name__ == "__main__":
    unittest.main()
