"""Physics measurements and selection rules for the GigaBrain search."""

import os
import unittest

import numpy as np
import torch

from fighter.model import speed_limits
from fighter.planner.velocity import (
    METRICS,
    SKILLS,
    Screen,
    clean,
    rank,
    reshape,
    stats,
)


class TestVelocity(unittest.TestCase):
    def test_reject_invalid_variants(self):
        for p in (
            np.zeros(13),
            np.zeros((12, 2)),
            np.full(12, np.nan),
            np.full(18, 1.1),
        ):
            with self.assertRaises(ValueError):
                reshape("left_punch", np.zeros((38, 36)), p)
        with self.assertRaises(ValueError):
            reshape("step_forward", np.zeros((38, 36)), np.zeros(12))

    def test_scoring(self):
        rows = np.zeros((4, 2, len(METRICS)))
        rows[:, :, 4] = 1
        rows[:, :, 9] = 5
        rows[1:, :, 0] = 1
        rows[1:, :, 2] = 4
        rows[1:, :, 10] = 2
        rows[2, :, 10] = 3
        rows[3, :, 6] = 0.02
        self.assertEqual(list(np.argsort(rank(rows))), [3, 0, 1, 2])
        self.assertFalse(clean(rows[3]).any())
        self.assertIsNone(stats(rows[0])["contact_forward_mps"])
        self.assertEqual(stats(rows[2])["contact_forward_mps"], 3)
        rows[2, 0, 0] = 0
        self.assertLess(rank(rows[2]), rank(rows[1]))

    def test_retime(self):
        for skill in SKILLS:
            source = np.zeros((80 if skill == "right_kick" else 38, 36))
            source[:, 3] = 1
            source[14, 15] = 1.7
            for sign in (-1, 1):
                q = reshape(skill, source, np.full(12, sign))
                np.testing.assert_allclose(q[[0, -1]], source[[0, -1]], atol=1e-6)
                np.testing.assert_allclose(np.linalg.norm(q[:, 3:7], axis=1), 1)
                self.assertLess(
                    (abs(np.diff(q[:, 7:], axis=0)) * 50 / speed_limits()).max(), 0.971
                )

    @unittest.skipUnless(
        os.getenv("G1_BOX_TEST") == "1", "Needs retargeted assets and CUDA"
    )
    def test_reference_and_limits(self):
        from fighter.specialists.train import reference

        screen = Screen()
        for skill in SKILLS:
            q, _ = reference(skill, 1, True)
            self.assertTrue(screen.accepts(q))
            self.assertFalse(screen.accepts(q[:0]))
            for size in (12, 16, 18):
                p = screen.pose(skill, q, np.zeros(size))
                np.testing.assert_allclose(p[[0, -1]], q[[0, -1]], atol=1e-6)
                self.assertLess(
                    (abs(np.diff(p[:, 7:], axis=0)) * 50 / speed_limits()).max(), 0.971
                )
            q[4, 14] = 4
            self.assertFalse(screen.accepts(q))

    @unittest.skipUnless(os.getenv("G1_BOX_TEST") == "1", "Needs CUDA")
    def test_precontact_difference_both_seats(self):
        from fighter.planner.native import Kernels

        k = Kernels()
        dev = "cuda"

        def zeros(*size):
            return torch.zeros(*size, device=dev)

        geom = zeros(2, 8, 3)
        ids = torch.tensor([[3, 4, 0], [1, 2, 7]], device=dev)
        role = torch.tensor([2, 4, 3, 2], device=dev)
        lane = zeros(4, 13)
        lane[:, 3] = -1
        pose = zeros(4, 36)
        pose[1::2, 0] = 1
        prev = zeros(4, 3, 3)
        out = zeros(4, 4)
        tick = torch.tensor([601], device=dev, dtype=torch.int32)

        def step():
            k.launch(
                "velocity", 4, geom, ids, role, lane, pose, tick, prev, out, 8, 4, 500
            )

        step()
        geom[0, 3, 0] = 0.008
        geom[0, 7, 0] = -0.006
        geom[1, 4, 0] = 0.004
        geom[1, 1, 0] = -0.002
        geom[1, 1, 2] = 0.002
        lane[:, 3] = 1
        step()
        geom.mul_(9)
        lane[:, 3] = 2
        step()
        np.testing.assert_allclose(
            out.cpu().numpy(),
            [[4, 4, 4, 1.2], [3, 3, 3, 1.2], [2, 2, 2, 1.2], [1, 1, 2**0.5, 1.2]],
            atol=1e-6,
        )

    @unittest.skipUnless(os.getenv("G1_BOX_TEST") == "1", "Needs GigaBrain and Warp")
    def test_search_does_not_replace_footwork(self):
        from fighter.planner.arena import gpu
        from fighter.planner.boxing import DATA
        from fighter.planner.repertoire import PLANS
        from fighter.planner.velocity_final import experimental_combat

        with gpu():
            m = experimental_combat(4, DATA / "velocity" / "motions.json")
            for action, seq in enumerate(PLANS):
                expected = [
                    k + "@search"
                    if k in {"left_punch", "right_punch", "right_side_kick"}
                    else k
                    for k in seq
                ]
                self.assertEqual(
                    [m.names[k] for k in m.plans[action].tolist() if k], expected
                )
            m.start(np.full(4, 0.56), np.arange(4))
            _, mask, _ = m.observe()
            actions = torch.zeros_like(m.ids)
            actions[::2] = torch.tensor([18, 21, 24, 28], device=m.device)
            m.advance(actions, mask)
            self.assertTrue(torch.all(m.started[::2] == m.plans[actions[::2], 0]))
            self.assertEqual(m.observe()[0].shape, (8, 223))
            self.assertFalse(m.errors.any())
            m.a.check()
