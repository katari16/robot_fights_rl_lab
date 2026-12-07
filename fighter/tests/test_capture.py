"""Actual physics and input lifecycle tests for imitation data collection."""

import json
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from fighter.capture import verify
from fighter.dataset import export
from fighter.demo import LiveSimulation
from fighter.world import World


class CaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = World(robot_model="boxing_agile")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.live = LiveSimulation(
            self.world, capture_dir=Path(self.temp.name) / "episodes", episode_seconds=1
        )
        self.live.command(
            {"type": "record_start", "source": "scripted_test", "separation": 0.65}
        )

    def request(self, skill):
        return self.live.command(
            {"type": "skill", "player": 0, "skill": skill, "source": "scripted_test"}
        )

    def test_commands_timebase_torque_and_terminal_alignment(self):
        self.assertTrue(self.request("left_punch")["accepted"])
        self.assertFalse(self.request("right_punch")["accepted"])
        for _ in range(50):
            self.live.heartbeat = time.monotonic()
            self.live.advance()
        path = Path(self.live.last_recording)
        result = verify(path)
        self.assertEqual(
            (result["steps"], result["human_commands"], result["reason"]),
            (50, 0, "time_limit"),
        )
        with np.load(path / "trajectory.npz") as d:
            self.assertEqual(d["qpos"].shape, (51, 72))
            self.assertEqual(d["applied_torque"].shape, (50, 4, 58))
            self.assertGreater(np.abs(d["applied_torque"]).max(), 1)
            self.assertEqual(d["truncated"].sum(), 1)
            self.assertEqual(d["terminated"].sum(), 0)
        events = [
            json.loads(s) for s in (path / "events.jsonl").read_text().splitlines()
        ]
        cmds = [e for e in events if e["kind"] == "command"]
        self.assertEqual([e["accepted"] for e in cmds], [True, False])
        self.assertNotEqual(cmds[0]["observation"], cmds[1]["observation"])
        empty = export(path.parent, Path(self.temp.name) / "human-only")
        self.assertEqual(empty, [])
        fixture = export(path.parent, Path(self.temp.name) / "fixtures", True)
        self.assertEqual(fixture[0]["decisions"], 1)

    def test_disconnect_freezes_and_closes_without_extra_step(self):
        self.live.command({"type": "heartbeat", "connected": False})
        self.assertTrue(self.live.paused)
        self.assertIsNone(self.live.recorder)
        self.assertEqual(
            verify(self.live.last_recording)["reason"], "input_disconnected"
        )
        self.assertEqual(self.world.steps, 0)

    def test_timeout_and_reset_preserve_episode_boundary(self):
        self.live.heartbeat = time.monotonic() - self.live.input_timeout_s - 1
        self.live.advance()
        self.assertEqual(verify(self.live.last_recording)["reason"], "input_timeout")
        self.assertEqual(self.world.steps, 0)

    def test_source_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            self.live.command(
                {
                    "type": "skill",
                    "player": 0,
                    "skill": "guard",
                    "source": "human_gamepad",
                }
            )
        self.live.command({"type": "record_stop"})


class ExpandedSkillTests(unittest.TestCase):
    def test_new_human_skill_preserves_frozen_opponent_contract(self):
        from fighter.video_skill import with_livestream_guard

        ROOT = Path(__file__).resolve().parents[2]

        world = World(
            clips=with_livestream_guard("boxing_agile", "mujoco"),
            robot_model="boxing_agile",
        )
        live = LiveSimulation(
            world, ROOT / "fighter/checkpoints/agile_1024/initial.zip"
        )
        self.assertEqual(len(live.observer.names), 6)
        self.assertEqual(len(live.policy_observer.names), 5)
        self.assertTrue(
            live.command({"type": "skill", "player": 0, "skill": "guard_livestream"})[
                "accepted"
            ]
        )
        live.advance()
        self.assertEqual(live.observer.observe(0).shape, (109,))
        self.assertEqual(live.policy_observer.observe(1).shape, (108,))
        self.assertIsNone(live.error)


if __name__ == "__main__":
    unittest.main()
