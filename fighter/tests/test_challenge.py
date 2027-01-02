"""Policy boundary and paired G1 scoring. No GPU is needed for these tests."""

import json
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from fighter.challenge_server import Challenges, standings
from fighter.planner.challenge import PROTOCOL, STARTS, N, contract, report, verify
from fighter.planner.repertoire import COMMANDS
from fighter.planner.starter import starter
from fighter.planner.velocity_followup import select
from fighter.worker import PlannerWorker, Worker


class ChallengeTests(unittest.TestCase):
    def test_contract(self):
        spec = contract()
        root = Path(__file__).parents[1] / "checkpoints/challenge"
        self.assertEqual(
            json.loads(json.dumps(spec)),
            json.loads((root / "contract.json").read_text()),
        )
        with PlannerWorker((root / "revised32.onnx").read_bytes()) as worker:
            mask = np.zeros((N, 33), bool)
            mask[:, 0] = True
            np.testing.assert_array_equal(
                worker.predict(np.zeros((N, 223), np.float32), mask), 0
            )
        self.assertEqual(N, PlannerWorker.worlds)
        self.assertEqual(spec["inputs"], {"obs": [1, 223], "mask": [1, 33]})
        self.assertEqual(spec["commands"], COMMANDS)
        self.assertEqual(len(spec["joint_order"]), 29)
        for group, start, stop in (("body_offsets", 0, 86), ("shared", 172, 223)):
            indices = []
            for key in spec[group]:
                lo, _, hi = key.partition(":")
                indices.extend(range(int(lo), int(hi) if hi else int(lo) + 1))
            self.assertEqual(indices, list(range(start, stop)))
        with self.assertRaises(ValueError):
            Challenges.plan(None, {"mode": "custom"})

    def test_mask_and_isolated_memory(self):
        # Deliberately scores illegal actions highly. Each row's observation
        # becomes its own preferred action on the next step only.
        inputs = [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, n])
            for name, n in (("obs", 223), ("mask", 33), ("state_h", 33))
        ]
        outputs = [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 33])
            for name in ("logits", "next_h")
        ]
        graph = helper.make_graph(
            [
                helper.make_node("Identity", ["state_h"], ["logits"]),
                helper.make_node("MatMul", ["obs", "W"], ["next_h"]),
            ],
            "recurrent",
            inputs,
            outputs,
            [numpy_helper.from_array(np.eye(223, 33, dtype=np.float32), "W")],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
        )
        obs = np.eye(223, dtype=np.float32)[1 : N + 1]
        mask = np.ones((N, 33), bool)
        with PlannerWorker(model.SerializeToString()) as worker:
            np.testing.assert_array_equal(worker.predict(obs, mask), 0)
            np.testing.assert_array_equal(
                worker.predict(obs, mask), np.arange(1, N + 1)
            )
            mask[:, 1:] = False
            np.testing.assert_array_equal(worker.predict(obs, mask), 0)
            worker.reset()
            np.testing.assert_array_equal(worker.predict(obs, ~mask), 1)

    def test_starters_and_boundary(self):
        for style, expected in (("jab", 21), ("mixed", 18)):
            obs = np.zeros((N, 223), np.float32)
            mask = np.zeros((N, 33), bool)
            mask[:, [0, 18, 21, 30]] = True
            with PlannerWorker(starter(style)) as worker:
                np.testing.assert_array_equal(worker.predict(obs, mask), expected)
        with self.assertRaisesRegex(ValueError, "Expected obs"):
            Worker(starter("jab"))
        with self.assertRaisesRegex(ValueError, "Expected planner"):
            PlannerWorker(
                (
                    Path(__file__).parents[1] / "checkpoints/eval/student.onnx"
                ).read_bytes()
            )
        model = onnx.load_model_from_string(starter("mixed"))
        bias = model.graph.initializer[1]
        bias.CopyFrom(numpy_helper.from_array(np.full(33, np.inf, np.float32), "b"))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            PlannerWorker(model.SerializeToString())

    def test_seats_and_terminal_precedence(self):
        trace = np.zeros((N, 4, 87))
        trace[:, :3, -1] = 1
        trace[:, 2, 72:74] = [4, 1]
        trace[:, 3, 72:74] = [10, 12]
        trace[4, 2, 82] = 0.021
        trace[6, 2, 84] = 1.01
        lost = np.zeros((N, 2), bool)
        lost[2:4, 0] = True
        lost[4:6] = True
        result, score = report(trace, lost, ["hold"])
        self.assertEqual(
            [b["result"] for b in result["bouts"]],
            ["win", "loss", "loss", "win", "draw", "draw", "win", "loss"],
        )
        self.assertEqual(
            score, {"wins": 3, "draws": 2, "losses": 3, "score": 0.5, "flags": 2}
        )
        for i, b in enumerate(result["bouts"]):
            self.assertEqual(b["ticks"], 2)
            self.assertEqual(b["seed"], STARTS[i // 2][1])
            self.assertEqual(b["points"], [4, 1])
            self.assertEqual(b["seat"], i % 2)

    def test_latest_ranked_only(self):
        base = {
            "protocol": PROTOCOL,
            "mode": "ranked",
            "username": "test",
            "sha256": "a",
            "status": "done",
            "score": 1,
            "created": "1",
        }
        latest = dict(base, score=0, created="2")
        other = dict(base, sha256="b", score=0.5)
        rows = [
            base,
            other,
            latest,
            dict(base, created="3", mode="practice"),
            dict(base, created="4", status="error"),
            dict(base, created="5", protocol="old"),
        ]
        self.assertEqual(standings(rows), [other, latest])

    def test_pinned_weights_and_candidate_gate(self):
        from io import BytesIO

        fake = BytesIO()
        np.savez(fake, weights=np.zeros(4))
        fake.seek(0)
        with self.assertRaisesRegex(ValueError, "Impact 32"):
            verify(fake)
        rows = np.zeros((3, 4, 13))
        rows[:, :, 4] = 1
        rows[1:, :, 0] = 1
        rows[1, :, 10] = 9
        rows[1, 0, 6] = 0.05
        self.assertEqual(select(rows), 2)


if __name__ == "__main__":
    unittest.main()
