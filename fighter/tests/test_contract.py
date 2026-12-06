"""Integration checks for the stateful controller and match contract."""

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from stable_baselines3.common.env_checker import check_env
from fighter.controller import Policy
from fighter.env import SkillFightEnv, SkillDecisionEnv
from fighter.model import library, nominal, build_spec
from fighter.world import World


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = World(policy=Policy())
        if not {"left_punch", "right_punch", "right_kick"}.issubset(cls.world.clips):
            raise RuntimeError(
                "Qualify the core strikes before running integration tests"
            )

    def setUp(self):
        self.world.reset()

    def test_upstream_observation_dimensions(self):
        policy = self.world.controllers[0].policy
        self.assertEqual(policy.encoder.get_inputs()[0].shape[-1], 444)
        self.assertEqual(policy.decoder.get_inputs()[0].shape[-1], 157)

    def test_mirrored_players_have_matching_initial_observations(self):
        env = SkillFightEnv(world=self.world)
        env.reset(seed=12, options={"separation": 0.6})
        np.testing.assert_allclose(env.observe(0), env.observe(1), atol=1e-6)

    def test_request_preserves_state_and_recurrent_memory(self):
        for _ in range(25):
            self.world.step()
        before = self.world.data.qpos.copy()
        cache = {k: v.copy() for k, v in self.world.controllers[0].cache.items()}
        self.assertTrue(self.world.command(0, "left_punch"))
        np.testing.assert_array_equal(before, self.world.data.qpos)
        for key, value in cache.items():
            np.testing.assert_array_equal(value, self.world.controllers[0].cache[key])
        self.assertFalse(self.world.command(0, "right_kick"))
        self.assertEqual(self.world.controllers[0].skill, "left_punch")

    def test_each_tracker_owns_its_history(self):
        a, b = self.world.controllers
        for key in a.cache:
            self.assertFalse(np.shares_memory(a.cache[key], b.cache[key]))
        self.world.step()
        a.cache["abs_position"][:] = 0
        self.assertGreater(float(b.cache["abs_position"].max()), 0)

    def test_busy_action_mask_and_hold_cannot_cancel(self):
        env = SkillFightEnv(world=self.world, opponent="hold")
        env.reset(seed=8, options={"side": 0})
        self.world.command(0, "left_punch")
        self.assertEqual(np.flatnonzero(env.action_masks()).tolist(), [0])
        env.step(0)
        self.assertEqual(self.world.controllers[0].skill, "left_punch")
        self.assertEqual(self.world.controllers[0].frame, 10)

    def test_real_contact_awards_at_most_one_point_per_strike(self):
        self.world.reset(0.55)
        self.world.command(0, "left_punch")
        for _ in range(len(self.world.clips["left_punch"]["joint_pos"]) + 50):
            self.world.step()
        self.assertEqual(self.world.score.tolist(), [1, 0])
        self.assertEqual(len(self.world.events), 1)
        self.assertGreaterEqual(self.world.events[0]["normal_force_n"], 10)

    def test_hold_does_not_score(self):
        self.world.reset(0.55)
        for _ in range(50):
            self.world.step()
        self.assertEqual(self.world.score.tolist(), [0, 0])

    def test_terminal_result_uses_player_perspective(self):
        env = SkillFightEnv(world=self.world, opponent="hold")
        for side, expected in [(0, -5), (1, 5)]:
            env.reset(seed=3, options={"side": side})
            self.world.data.qpos[0] = 2.3
            with patch.object(self.world, "step"):
                _, reward, terminated, truncated, info = env.step(0)
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertEqual(reward, expected)
            self.assertEqual(info["outcome"], expected // 5)

    def test_match_clock_is_terminal(self):
        env = SkillFightEnv(world=self.world, opponent="hold", episode_seconds=0.2)
        env.reset(seed=4)
        _, reward, terminated, truncated, _ = env.step(0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(reward, 0)

    def test_reference_fps_is_not_silently_assumed(self):
        with tempfile.TemporaryDirectory() as directory:
            np.savez(
                Path(directory) / "bad.npz", qpos=np.tile(nominal(), (2, 1)), fps=[30]
            )
            with self.assertRaises(ValueError):
                library(directory)

    def test_gymnasium_contract(self):
        check_env(SkillFightEnv(world=self.world, episode_seconds=0.4))


class BoxingContractTests(ContractTests):
    @classmethod
    def setUpClass(cls):
        cls.world = World(policy=Policy(), robot_model="boxing")

    def test_gloves_preserve_dynamics_and_joint_order(self):
        base = build_spec("benchmark").compile()
        boxing = self.world.model
        self.assertEqual((base.nq, base.nv, base.nu), (boxing.nq, boxing.nv, boxing.nu))
        self.assertEqual(
            [base.joint(i).name for i in range(base.njnt)],
            [boxing.joint(i).name for i in range(boxing.njnt)],
        )
        for field in [
            "body_mass",
            "body_inertia",
            "body_ipos",
            "body_iquat",
            "body_pos",
            "body_quat",
            "jnt_axis",
            "jnt_pos",
            "jnt_range",
            "actuator_gainprm",
            "actuator_biasprm",
            "actuator_forcerange",
        ]:
            np.testing.assert_array_equal(
                getattr(base, field), getattr(boxing, field), err_msg=field
            )
        for i in range(2):
            for side in ["left", "right"]:
                geom = boxing.geom(f"g1_{i}/{side}_hand_collision")
                self.assertEqual(int(boxing.mesh_facenum[int(geom.dataid[0])]), 156)


class DecisionEventTests(unittest.TestCase):
    def test_decision_rollout_preserves_physics_and_match_return(self):
        shared = Policy()
        tick = SkillFightEnv(
            world=World(policy=shared, robot_model="boxing"), opponent="random"
        )
        event = SkillDecisionEnv(
            world=World(policy=shared, robot_model="boxing"), opponent="random"
        )
        for env in [tick, event]:
            env.reset(seed=814, options={"side": 0, "separation": 0.6})
        action = tick.names.index("left_punch")
        obs, total, terminated, truncated, info = tick.step(action)
        while not (terminated or truncated) and not tick.world.ready(0):
            obs, reward, terminated, truncated, info = tick.step(0)
            total += reward
        actual, reward, done, cut, details = event.step(action)
        np.testing.assert_array_equal(event.world.data.qpos, tick.world.data.qpos)
        np.testing.assert_array_equal(actual, obs)
        self.assertEqual((reward, done, cut), (total, terminated, truncated))
        self.assertEqual(details["elapsed_control_ticks"], tick.world.steps)

    def test_match_can_end_during_an_unfinished_skill(self):
        env = SkillDecisionEnv(episode_seconds=0.4, opponent="hold")
        env.reset(seed=92)
        _, _, done, cut, info = env.step(env.names.index("right_kick"))
        self.assertTrue(done)
        self.assertFalse(cut)
        self.assertEqual(info["elapsed_control_ticks"], 20)


if __name__ == "__main__":
    unittest.main()
