"""Stateful GigaBrain ONNX control using the released benchmark contract."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from evaluation.run import (
    ACTION_SCALE,
    DEFAULT_ANGLES,
    DEFAULT_OBSERVATIONS_CONFIG,
    HARDWARE_TO_POLICY,
    _encoder_input,
    _policy_input,
    resolve_policy_observations,
)

MODEL_DIR = Path(__file__).resolve().parent / "models/gigabrain"


class Policy:
    """Immutable sessions shared across robots; each Controller owns its cache."""

    def __init__(self, directory=MODEL_DIR):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.encoder = ort.InferenceSession(
            str(directory / "policy_encoder.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )
        self.decoder = ort.InferenceSession(
            str(directory / "policy_decoder.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )
        inputs = {x.name: x for x in self.decoder.get_inputs()}
        self.observations = resolve_policy_observations(
            inputs["obs_dict"].shape[1], DEFAULT_OBSERVATIONS_CONFIG
        )
        self.cache_shapes = {
            n: tuple(int(d) for d in inputs[n].shape)
            for n in ("past_key_values", "cache_valid", "abs_position")
        }
        self.output_names = [x.name for x in self.decoder.get_outputs()]


class Controller:
    def __init__(self, policy, library):
        self.policy, self.library = policy, library
        self.reset()

    def reset(self):
        self.cache = {
            n: np.zeros(shape, np.float32)
            for n, shape in self.policy.cache_shapes.items()
        }
        self.reset_motion()

    def reset_motion(self):
        self.last_action = np.zeros(29)
        self.frame, self.skill = 0, "hold"
        self.origin = np.zeros(3)
        self.heading = Rotation.identity()

    @property
    def busy(self):
        return self.skill != "hold" and self.frame < len(
            self.library[self.skill]["joint_pos"]
        )

    def start(self, skill, qpos):
        if skill not in self.library:
            raise ValueError(f"Unknown skill {skill}")
        if self.busy:
            return False
        # Rebase the reference at a skill boundary; never rewrite robot state.
        self.origin = np.array([qpos[0], qpos[1], 0.0])
        rotation = Rotation.from_quat(qpos[[4, 5, 6, 3]])
        forward = rotation.apply([1, 0, 0])
        self.heading = Rotation.from_euler("z", np.arctan2(forward[1], forward[0]))
        self.frame, self.skill = 0, skill
        return True

    def inputs(self, qpos, qvel, qacc):
        local = np.array(qpos, copy=True)
        local[:3] = self.heading.inv().apply(qpos[:3] - self.origin)
        local[3:7] = (
            self.heading.inv() * Rotation.from_quat(qpos[[4, 5, 6, 3]])
        ).as_quat()[[3, 0, 1, 2]]
        vel, acc = np.array(qvel, copy=True), np.array(qacc, copy=True)
        vel[:3], acc[:3] = (
            self.heading.inv().apply(qvel[:3]),
            self.heading.inv().apply(qacc[:3]),
        )
        data = SimpleNamespace(qpos=local, qvel=vel, qacc=acc)
        motion = self.library[self.skill]
        frame = min(self.frame, len(motion["joint_pos"]) - 1)
        encoded = _encoder_input(frame, motion, local)
        return data, encoded

    def step(self, qpos, qvel, qacc):
        data, encoded = self.inputs(qpos, qvel, qacc)
        token = self.policy.encoder.run(None, {"obs_dict": encoded})[0]
        obs = _policy_input(
            data,
            np.arange(7, 36),
            np.arange(6, 35),
            self.last_action,
            token,
            np.array([0, 0, -9.81]),
            self.policy.observations,
        )
        outputs = dict(
            zip(
                self.policy.output_names,
                self.policy.decoder.run(None, {"obs_dict": obs, **self.cache}),
                strict=True,
            )
        )
        self.cache = {
            "past_key_values": outputs["present_key_values"],
            "cache_valid": outputs["present_cache_valid"],
            "abs_position": outputs["present_abs_position"],
        }
        self.last_action = outputs["action"][0].astype(float)
        if not np.isfinite(self.last_action).all():
            raise FloatingPointError("Nonfinite GigaBrain action")
        self.frame += 1
        return DEFAULT_ANGLES + self.last_action[HARDWARE_TO_POLICY] * ACTION_SCALE
