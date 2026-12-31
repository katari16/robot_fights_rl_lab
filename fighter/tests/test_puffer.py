"""PuffeRL's actor and reward boundary must preserve the fight contract."""

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from fighter.env import SkillDecisionEnv
from fighter.world import World

HAS_PUFFER = importlib.util.find_spec("pufferlib") is not None
if HAS_PUFFER:
    from fighter.puffer import (
        FighterPufferEnv,
        SkillPolicy,
        probabilities,
        league_paths,
        REWARD_SCALE,
    )


@unittest.skipUnless(HAS_PUFFER, "requires the puffer optional dependency")
class PufferTests(unittest.TestCase):
    def test_population_paths_survive_moving_the_run(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "league.json"
            absolute = Path(directory) / "external.zip"
            path.write_text(
                json.dumps({"checkpoints": ["anchors/actor.zip", str(absolute)]})
            )
            self.assertEqual(
                league_paths(path),
                [str(Path(directory) / "anchors/actor.zip"), str(absolute)],
            )

    def test_actor_masks_match_saved_baseline(self):
        source = MaskablePPO.load(
            "fighter/checkpoints/mjlab_128/round_00.zip", device="cpu"
        )
        policy = SkillPolicy(copy.deepcopy(source.policy))
        observations = torch.randn(4, 108)
        masks = np.array(
            [[1, 1, 1, 1, 1], [1, 0, 0, 0, 0], [1, 0, 1, 1, 0], [1, 1, 0, 0, 1]], bool
        )
        with torch.no_grad():
            logits, _ = policy(torch.cat((observations, torch.tensor(masks)), dim=1))
            expected = source.policy.get_distribution(
                observations, action_masks=masks
            ).distribution.probs
        torch.testing.assert_close(logits.softmax(-1), expected, atol=1e-6, rtol=1e-6)
        self.assertTrue(torch.all(logits.softmax(-1)[~masks] == 0))

    def test_terminal_reward_survives_autoreset_and_scaling(self):
        with tempfile.TemporaryDirectory() as directory:
            league = Path(directory) / "league.json"
            league.write_text(json.dumps({"checkpoints": []}))
            native = FighterPufferEnv(
                league, directory, backend="mujoco", robot_model="boxing"
            )
            native.env = SkillDecisionEnv(
                world=World(robot_model="boxing"), episode_seconds=0.2, opponent="hold"
            )
            native.reset(seed=12)
            # Start the final tick already outside the arena: the unambiguous
            # ring-out result must not be erased when the next match resets.
            own = native.env.agent_side
            native.env.world.data.qpos[36 * own] = 2.3
            with patch.object(native.env.world, "step"):
                obs, reward, terminal, truncation, _ = native.step([0])
            self.assertEqual(float(reward[0]), -5 * REWARD_SCALE)
            self.assertTrue(terminal[0])
            self.assertFalse(truncation[0])
            self.assertEqual(native.env.decisions, 0)
            self.assertTrue(np.all(obs[0, -len(native.names) :] == 1))
            self.assertEqual(native.env.world.score.tolist(), [0, 0])

    def test_pfsp_keeps_all_opponents_and_prioritizes_losses(self):
        p = probabilities([0.0, 0.5, 1.0])
        self.assertGreater(p[0], p[1])
        self.assertGreater(p[1], p[2])
        self.assertGreater(p[2], 0)
        self.assertAlmostEqual(p.sum(), 1)


if __name__ == "__main__":
    unittest.main()
