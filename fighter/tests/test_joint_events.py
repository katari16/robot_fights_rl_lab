"""Synthetic 500 Hz excursion records in both seats and an unaffected world."""

import os
import unittest
import torch

from fighter.planner.arena import gpu
from fighter.planner.native import Kernels


@unittest.skipUnless(os.environ.get("G1_RULES_GPU") == "1", "requires CUDA")
class JointEventsTests(unittest.TestCase):
    def test_first_worst_and_no_violation(self):
        with gpu():
            k = Kernels()

            def zeros(*shape, dtype=torch.float32):
                return torch.zeros(shape, device="cuda", dtype=dtype)

            n, depth = 4, 20
            q, v = zeros(n, 36), zeros(n, 35)
            target, history, ctrl = zeros(n, 29), zeros(depth, n, 29), zeros(n, 29)
            delay = zeros(n, 29, dtype=torch.int32)
            params = torch.ones(5, 29, device="cuda")
            limits = torch.tensor([[-1.0, 1.0]] * 29, device="cuda")
            tick = torch.tensor([513], device="cuda", dtype=torch.int32)
            skill = torch.tensor([18, 20, 0, 0], device="cuda")
            frame = torch.tensor([2, 4, 0, 0], device="cuda")
            active = torch.tensor([True, True, False, False], device="cuda")
            samples, nefc, events = (
                zeros(n, 4),
                zeros(2, dtype=torch.int32),
                zeros(n, 2, 20),
            )
            events[:, :, 1] = -1
            q[0, 11], q[1, 17] = -1.03, 1.04
            v[0, 10], ctrl[0, 4], target[0, 4] = -2.0, 0.7, -0.8
            delay[0, 4] = 3
            history[(512 - 3) % depth, 0, 4] = -0.75
            samples[0] = torch.tensor([1.0, 2.0, 3.0, 1.0], device="cuda")
            nefc[0] = 12

            def run():
                k.launch(
                    "joint_events",
                    n,
                    q,
                    v,
                    target,
                    history,
                    delay,
                    ctrl,
                    params,
                    limits,
                    tick,
                    skill,
                    frame,
                    active,
                    samples,
                    nefc,
                    events,
                    n,
                    depth,
                )

            inputs = (
                q,
                v,
                target,
                history,
                delay,
                ctrl,
                params,
                limits,
                tick,
                skill,
                frame,
                active,
                samples,
                nefc,
            )
            saved = [x.clone() for x in inputs]
            run()
            for before, after in zip(saved, inputs, strict=True):
                torch.testing.assert_close(before, after, rtol=0, atol=0)
            out = events.cpu()
            self.assertEqual(out[0, 0, 1], 4)
            self.assertEqual(out[1, 0, 1], 10)
            self.assertEqual(out[0, 0, 2], 513)
            self.assertEqual(out[0, 0, 3], -1)
            self.assertEqual(out[1, 0, 3], 1)
            self.assertAlmostEqual(out[0, 0, 8].item(), -0.75)
            self.assertEqual(out[0, 0, 9], -2)
            self.assertEqual(out[0, 0, 19], 12)
            self.assertTrue((out[2:, :, 1] == -1).all())
            q[0, 12] = 1.06
            tick += 1
            run()
            out = events.cpu()
            self.assertEqual(out[0, 0, 1], 4)
            self.assertEqual(out[0, 0, 2], 513)
            self.assertEqual(out[0, 1, 1], 5)
            self.assertEqual(out[0, 1, 2], 514)
            self.assertAlmostEqual(out[0, 1, 0].item(), 0.06, places=6)
            self.assertEqual(q[0, 12], 1.06)


if __name__ == "__main__":
    unittest.main()
