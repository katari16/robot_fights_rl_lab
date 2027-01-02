"""Run with the fighter environment. Set G1_NATIVE_TEST=1 for GPU integration."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from fighter.planner import ACTIONS, CLIPS
from fighter.planner.task import (
    ROUTES,
    normalized_points_falls_v1,
    resolve_mask,
    select_dummy,
)


class Rules(unittest.TestCase):
    def test_mask(self):
        mask = resolve_mask(
            torch.tensor([False, True]), torch.tensor([i in ROUTES for i in range(33)])
        )
        self.assertEqual(len(ACTIONS), 33)
        self.assertEqual(mask[0].nonzero().flatten().tolist(), [0])
        self.assertEqual(mask[1].nonzero().flatten().tolist(), [0, *ROUTES])
        self.assertEqual(len(set(ROUTES.values())), len(CLIPS))
        self.assertEqual(CLIPS[ROUTES[18]], "right_kick")
        self.assertFalse(mask[:, 16].any())

    def test_script(self):
        distance = torch.tensor([0.6, 0.9, 1.3, 1.4, 0.6, 0.6])
        bearing = torch.tensor([0.0, 0.0, 0.0, 0.17, -0.2, 0.0])
        mask = torch.ones(6, 33, dtype=torch.bool)
        mask[-1, 1:] = False
        chosen = select_dummy(distance, bearing, torch.full((6,), 21), mask)
        self.assertEqual(chosen.tolist(), [3, 21, 2, 6, 7, 0])

    def test_reward(self):
        actual = normalized_points_falls_v1(
            torch.tensor([1.0, 0, 0, 500, 0]),
            torch.tensor([0.0, 2, 0, 0, 0]),
            torch.tensor([0, 1, 1, 0, 0]),
        )
        torch.testing.assert_close(actual, torch.tensor([0.01, -0.03, -0.01, 1.0, 0.0]))


@unittest.skipUnless(
    os.environ.get("G1_NATIVE_TEST") == "1",
    "requires a built native library, CUDA and local G1 assets",
)
class Integration(unittest.TestCase):
    def test_controller(self):
        from scipy.spatial.transform import Rotation

        from fighter.controller import Controller, Policy
        from fighter.model import nominal
        from fighter.planner.tracker import Tracker, clips

        motions = clips()
        policy = Policy()
        n = len(CLIPS)
        tr = Tracker(n, "cuda", motions)
        rng = np.random.default_rng(42)
        q = np.tile(nominal(), (n, 1))
        q[:, :2] = rng.normal(size=(n, 2))
        q[:, 3:7] = Rotation.random(n, random_state=rng).as_quat()[:, [3, 0, 1, 2]]
        c = [Controller(policy, motions) for _ in CLIPS]
        for j, key in enumerate(CLIPS):
            c[j].start(key, q[j])

        def cuda(x):
            return torch.as_tensor(x, device="cuda", dtype=torch.float32)

        tr.start(
            cuda(q),
            torch.arange(n, device="cuda"),
            torch.ones(n, device="cuda", dtype=torch.bool),
        )
        worst = 0
        one_step = 0
        encoded_error = 0
        for _ in range(75):
            q[:, 7:] += rng.normal(size=(n, 29)) * 0.003
            v = rng.normal(size=(n, 35))
            oracle = np.concatenate(
                [
                    policy.encoder.run(
                        None, {"obs_dict": x.inputs(q[j], v[j], v[j])[1]}
                    )[0]
                    for j, x in enumerate(c)
                ]
            )
            encoded_error = max(
                encoded_error,
                float(np.max(abs(tr.inputs(cuda(q)).cpu().numpy() - oracle))),
            )
            expected = np.stack([x.step(q[j], v[j], v[j]) for j, x in enumerate(c)])
            actual = tr.step(cuda(q), cuda(v)).cpu().numpy()
            err = abs(expected - actual)
            if err.max() > worst:
                worst = float(err.max())
                peak = (int(tr.position[0]), CLIPS[err.max(1).argmax()])
            if int(tr.position[0]) == 1:
                one_step = worst
        print(
            "Maximum target error in radians",
            worst,
            peak,
            "first",
            one_step,
            "encoder",
            encoded_error,
        )
        # The recurrent check feeds each backend its own predictions. Allow
        # 0.01 degree over the whole stress test, with tighter local checks.
        self.assertLess(encoded_error, 2e-6)
        self.assertLess(one_step, 3e-6)
        self.assertLess(worst, np.deg2rad(0.01))

    def test_native(self):
        from fighter.planner.arena import Arena, gpu
        from fighter.planner.puffer5 import Trainer
        from fighter.planner.reset import Starts
        from fighter.planner.task import Match

        with gpu(), tempfile.TemporaryDirectory() as output:
            n = 32
            with self.assertRaises(ValueError):
                Trainer(n, 16, learning_rate=float("nan"))
            t = Trainer(n, 16, learning_rate=0.003)
            a = Arena(n)
            m = Match(a)
            m.start(np.full(n, 0.56), np.arange(n))
            pool = Starts(m)
            obs, mask, _ = m.observe()
            self.assertEqual(obs.shape, (2 * n, 223))
            self.assertTrue(torch.isfinite(obs).all())
            self.assertTrue(torch.equal(m.observe()[0], obs))
            self.assertEqual(mask.shape, (2 * n, 33))
            init = a.q.clone()
            tr = a.tracker
            cache = tr.cache[:, :, :2].clone()
            # Mixed terminal flags must restore only the lane that ended.
            actions = torch.zeros(2 * n, device="cuda", dtype=torch.long)
            actions[::2] = 21
            m.advance(actions, mask)
            self.assertTrue((m.observe()[1][::2, 1:] == 0).all())
            other = a.q[2:].clone()
            a.done[0] = True
            pool.recycle()
            self.assertTrue(torch.equal(a.q[:2], init[:2]))
            self.assertTrue(torch.equal(tr.cache[:, :, :2], cache))
            self.assertTrue(torch.equal(a.q[2:], other))
            self.assertEqual(tr.skill[:4].tolist(), [0, 0, 2, 0])
            self.assertTrue(torch.equal(a.history[0, :2], a.history[-1, :2]))
            a.step(119)
            self.assertGreater(float(a.lane[2::2, 0].sum()), 0)
            self.assertEqual(float(a.lane[1::2, 0].sum()), 0)
            self.assertGreater(float(a.lane[2::2, 1].sum()), 0)
            a.check()
            m.elapsed.fill_(5999)
            m.advance(torch.zeros_like(actions), m.observe()[1])
            self.assertTrue(a.done.all())
            pool.recycle()
            self.assertTrue(m.terminal.all())
            self.assertFalse(a.done.any())
            # Directly compare one delayed motor history with the CPU oracle.
            rng = np.random.default_rng(501)
            motor = a.motor
            motor.reset(44)
            a.delay[0].copy_(
                torch.as_tensor((motor.delay * 10 + 3) // 4, device="cuda")
            )
            q = a.q[:2].cpu().numpy().flatten()
            targets = rng.normal(size=(15, 58)).astype(np.float32)
            for i, target in enumerate(targets):
                a.tick.fill_(i)
                a.targets[:2].copy_(
                    torch.as_tensor(target.reshape(2, 29), device="cuda")
                )
                v = rng.normal(size=70).astype(np.float32)
                a.v[:2].copy_(torch.as_tensor(v.reshape(2, 35), device="cuda"))
                a.k.launch(
                    "motors",
                    58 * n,
                    a.q,
                    a.v,
                    a.targets,
                    a.delay,
                    a.params,
                    a.history,
                    a.tick,
                    a.ctrl,
                    58 * n,
                    len(a.history),
                )
                # At 500 Hz the physical lag is rounded up to whole 2 ms ticks.
                from fighter.actuators import torque_bounds

                lo, hi = torque_bounds(
                    v[motor.vids], motor.effort, motor.speed, motor.saturation
                )
                old = targets[
                    np.maximum(0, i - (motor.delay * 10 + 3) // 4), np.arange(58)
                ]
                expected = np.clip(
                    motor.kp * (old - q[motor.qids]) - motor.kd * v[motor.vids], lo, hi
                )
                np.testing.assert_allclose(
                    a.ctrl[0].cpu().numpy(), expected, atol=2e-5, rtol=1e-5
                )
            path = Path(output) / "native.npz"

            def batch():
                acts = []
                reward = torch.zeros(n, device="cuda")
                for i in range(t.horizon):
                    action, _ = t.forward(
                        i,
                        obs[::2].contiguous(),
                        reward,
                        (reward * 0 + float(i in (0, 7))),
                        mask[::2].byte().contiguous(),
                    )
                    self.assertTrue(mask[::2].gather(1, action[:, None]).all())
                    acts.append(action)
                    reward = (action == 21).float()
                t.update()
                return torch.stack(acts)

            before = t.state()["weights"]
            batch()
            self.assertFalse(np.array_equal(before, t.state()["weights"]))
            t.save(path)
            t.learning_rate = 0.0001
            with self.assertRaises(ValueError):
                t.load(path)
            t.learning_rate = 0.003
            acts = batch()
            after = t.state()
            t.load(path)
            self.assertTrue(torch.equal(acts, batch()))
            np.testing.assert_array_equal(after["weights"], t.state()["weights"])
