"""Check frame conventions and reset boundaries in motion-style supervision."""

from types import SimpleNamespace as NS
import unittest
import numpy as np
import torch
from style import MotionStyle, inverse_rotate, reference_features


class StyleTest(unittest.TestCase):
    def test_world_angular_velocity_is_rotated_into_root_frame(self):
        q = torch.tensor([[2**-0.5, 0., 0., 2**-0.5]])
        value = inverse_rotate(q, torch.tensor([[1., 0., 0.]]))
        torch.testing.assert_close(value, torch.tensor([[0., -1., 0.]]), atol=1e-6, rtol=0)

    def test_reference_pairs_never_cross_clip_boundary_and_use_oldest_first(self):
        data = {"fps": np.array([50]), "body_quat_w": np.tile([[[1.,0,0,0]]], (3,1,1)),
                "body_ang_vel_w": np.zeros((3,1,3)), "joint_pos": np.tile(np.arange(3)[:,None], (1,29)),
                "joint_vel": np.zeros((3,29))}
        features = reference_features(data)
        self.assertEqual(features.shape, (2,2,61))
        self.assertEqual(features[:, :, 3].tolist(), [[0.,1.],[1.,2.]])

    def test_style_history_restarts_only_for_finished_bouts(self):
        style = MotionStyle.__new__(MotionStyle)
        style.previous = torch.tensor([[7.], [8.]])
        style.current = lambda: torch.tensor([[0.], [9.]])
        style.after_step(torch.tensor([True, False]))
        self.assertEqual(style.previous.tolist(), [[0.], [8.]])


if __name__ == "__main__":
    unittest.main()
