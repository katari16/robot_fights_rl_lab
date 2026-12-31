"""Verify submitted ONNX inference, motor commands and the physical push protocol."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from evaluation.run import MUJOCO_TO_WBC_POLICY

from fighter.controller import Controller, Policy
from fighter.eval_server import Experiments
from fighter.skill_eval import cases, evaluate, make_world
from fighter.trackers import OBS_WIDTH, export_gigabrain, observation, schema
from fighter.worker import Worker

SAMPLES = Path(__file__).resolve().parents[1] / "checkpoints/eval"
STUDENT = (SAMPLES / "student.onnx").read_bytes()


class UploadTests(unittest.TestCase):
    def test_published_contract_matches_observation(self):
        spec = json.loads((SAMPLES / "contract.json").read_text())
        self.assertEqual(spec, schema())
        fields = spec["fields"].values()
        self.assertEqual(
            [i for a, b in fields for i in range(a, b)], list(range(OBS_WIDTH))
        )
        self.assertEqual(len(set(spec["joint_order"])), 29)

    def test_invalid_uploads(self):
        for kind, reason in [
            ("corrupt", "ONNX graph"),
            ("dynamic", "fixed float32"),
            ("width", "Expected obs"),
            ("external", "Embed all tensors"),
            ("nonfinite", "nonfinite"),
            ("unsafe_action", "numerical guard"),
            ("custom", "standard ONNX"),
        ]:
            with self.subTest(kind=kind):
                model = onnx.load_model_from_string(STUDENT)
                graph = model.graph
                if kind == "dynamic":
                    graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch"
                if kind == "width":
                    graph.input[0].type.tensor_type.shape.dim[1].dim_value = 93
                if kind == "external":
                    graph.initializer[0].data_location = onnx.TensorProto.EXTERNAL
                if kind in ("nonfinite", "unsafe_action"):
                    bias = graph.initializer[-1]
                    value = np.nan if kind == "nonfinite" else 500
                    bias.raw_data = np.full(29, value, np.float32).tobytes()
                if kind == "custom":
                    graph.node[0].domain = "custom"
                raw = (
                    b"bad checkpoint"
                    if kind == "corrupt"
                    else model.SerializeToString()
                )
                with self.assertRaisesRegex(ValueError, reason), Worker(raw):
                    self.fail("Invalid graph accepted")

    def test_trial_settings(self):
        self.assertEqual(len(set(cases("suite"))), 10)
        self.assertEqual(cases("guard", repeats=3), cases("guard") * 3)
        for value in (0, 11, -1, True, 2.5):
            with self.assertRaises(ValueError):
                cases("guard", repeats=value)
        for args in [
            ("guard", -1),
            ("hold", True),
            ("guard", 251),
            ("kick", 80),
            ("hold", 80, "up"),
        ]:
            with self.assertRaises(ValueError):
                cases(*args)

    def test_reject_unsafe_names_before_starting_inference(self):
        with tempfile.TemporaryDirectory() as root:
            store = Experiments(Path(root), None)
            for name, file in [
                ("../user", "a.onnx"),
                ("valid", "a.pt"),
                ("valid", "../a.onnx"),
            ]:
                with self.assertRaises(ValueError):
                    store.upload(name, file, STUDENT)
            self.assertEqual(store.models, {})
            self.assertEqual(list(Path(root).iterdir()), [])


class ControllerTests(unittest.TestCase):
    def test_composed_policy_and_recurrent_reset(self):
        w = make_world("mujoco")
        w.reset(separation=1.65, yaw=-np.pi / 2, parallel=True, motor_delay=2)
        original = Controller(Policy(), w.clips)
        original.start("left_punch", w.data.qpos[:36])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gigabrain.onnx"
            export_gigabrain(path)
            raw = path.read_bytes()
        with Worker(raw) as worker:
            for i, tracker in enumerate(w.controllers):
                tracker.policy = worker
                w.command(i, ("left_punch", "right_kick")[i])
            for tick in range(110):
                state = (w.data.qpos[:36], w.data.qvel[:35], w.data.qacc[:35])
                if tick == 0:
                    first_obs = observation(original, *state)
                expected = original.step(*state)
                w.step()
                if tick == 0:
                    first_action = original.last_action.copy()
                np.testing.assert_allclose(w.last_targets[:29], expected, atol=1e-6)
                spec = schema()
                target = (
                    spec["zero_angles_rad"] + original.last_action * spec["scale_rad"]
                )
                np.testing.assert_allclose(
                    target, expected[MUJOCO_TO_WBC_POLICY], atol=1e-6
                )
            worker.reset()
            for i in range(2):
                np.testing.assert_allclose(
                    worker.predict(first_obs, i), first_action, atol=1e-6
                )

    def check_push(self, backend):
        w = make_world(backend)
        loads = []
        step = w.physics.step

        def record():
            step()
            loads.append(w.data.xfrc_applied[w.torso].copy())

        with patch.object(w.physics, "step", side_effect=record):
            result = evaluate(w, STUDENT, cases("guard", 120, "right", "extension"))
        t = result["trials"][0]
        self.assertEqual(result["controller_calls"], 2 * (len(t["qpos"]) - 1))
        self.assertEqual(t["impulse_ns"], 24)
        self.assertEqual((t["start_frame"], t["end_frame"]), (80, 90))
        expected = np.zeros_like(loads)
        expected[320:360, 1, 0] = -120
        np.testing.assert_array_equal(loads, expected)
        self.assertTrue(t["clean"]["passed"])
        self.assertFalse(t["pushed"]["passed"])
        self.assertGreater(t["peak_separation_change_m"], 0.1)
        self.assertEqual(w.peak_contact_force, 0)
        json.dumps(result, allow_nan=False)

    def test_actual_mujoco_push(self):
        self.check_push("mujoco")

    @unittest.skipUnless(os.environ.get("RUN_MJLAB_TESTS") == "1", "requires CUDA")
    def test_actual_mjlab_push(self):
        with patch("mujoco.mj_step", side_effect=AssertionError("CPU physics used")):
            self.check_push("mjlab")
