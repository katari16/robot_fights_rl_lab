"""League G1 tracking contract, shared by local evaluation and ONNX exporters."""

import hashlib
from pathlib import Path

import numpy as np
from evaluation.run import (
    ACTION_SCALE,
    DEFAULT_ANGLES,
    EXPECTED_DOF_NAMES,
    HARDWARE_TO_POLICY,
    MUJOCO_TO_WBC_POLICY,
    _policy_input,
)

from fighter.controller import MODEL_DIR, Controller
from fighter.download import FILES

CONTRACT = "rsl-g1-v1"
OBS_WIDTH = 537
MAX_BYTES = 64 * 1024 * 1024
FIELDS = (
    "base_angular_velocity",
    "body_joint_positions",
    "body_joint_velocities",
    "last_actions",
    "gravity_dir",
)
STATE = {
    "past_key_values": [6, 2, 1, 4, 32, 64],
    "cache_valid": [1, 32],
    "abs_position": [1],
}


def schema():
    order = MUJOCO_TO_WBC_POLICY
    return {
        "contract": CONTRACT,
        "control_hz": 50,
        "physics_hz": 200,
        "inputs": {"obs": [1, OBS_WIDTH]},
        "outputs": {"action": [1, 29]},
        "dtype": "float32",
        "joint_order": [EXPECTED_DOF_NAMES[i] for i in order],
        "zero_angles_rad": DEFAULT_ANGLES[order].tolist(),
        "scale_rad": ACTION_SCALE[order].tolist(),
        "fields": {
            "angular_velocity_body_rad_s": [0, 3],
            "joint_position_minus_zero_rad": [3, 32],
            "joint_velocity_rad_s": [32, 61],
            "previous_action": [61, 90],
            "gravity_direction_body": [90, 93],
            "motion_mode": [93, 97],
            "reference_joint_position_rad": [97, 387],
            "relative_rotation_6d": [387, 447],
            "reference_displacement_m": [447, 477],
            "reference_position_in_body_m": [477, 507],
            "reference_gravity_direction": [507, 537],
        },
        "reference_frames": 10,
        "optional_memory": "state_NAME -> next_NAME; identical fixed float32 shapes, initially zero",
        "target": "joint_target_rad = zero_angles_rad + scale_rad * action",
    }


def observation(controller, qpos, qvel, qacc):
    """Build the same inputs for the submitted controller and the example trainer."""
    data, command = controller.inputs(qpos, qvel, qacc)
    proprio = _policy_input(
        data,
        np.arange(7, 36),
        np.arange(6, 35),
        controller.last_action,
        np.empty(0),
        np.array([0, 0, -9.81]),
        FIELDS,
    )
    return np.concatenate([proprio, command], axis=1)


class Tracker(Controller):
    """Use the same reference timing, anchoring and reset rules as the live demo."""

    def __init__(self, library, side):
        self.side = side
        super().__init__(None, library)

    def reset(self):
        self.reset_motion()

    def step(self, qpos, qvel, qacc):
        obs = observation(self, qpos, qvel, qacc)
        self.last_action = self.policy.predict(obs, self.side).astype(float)
        self.frame += 1
        return DEFAULT_ANGLES + self.last_action[HARDWARE_TO_POLICY] * ACTION_SCALE


def export_gigabrain(path, directory=MODEL_DIR):
    """Compose the pinned ONNX pair without retraining or changing the weights."""
    import onnx
    from onnx import TensorProto as T
    from onnx import compose
    from onnx import helper as h

    def load(name, prefix):
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != FILES[name]:
            raise ValueError(f"Unexpected {name} weights. Run fighter.download.")
        m = onnx.load_model_from_string(raw)
        if m.opset_import[0].version != 17:
            m = onnx.version_converter.convert_version(m, 17)
        return compose.add_prefix(m, prefix)

    enc = load("policy_encoder.onnx", "enc/")
    dec = load("policy_decoder.onnx", "dec/")

    def value(name, shape):
        return h.make_tensor_value_info(name, T.FLOAT, shape)

    ins = [value("obs", [1, OBS_WIDTH])]
    outs = [value("action", [1, 29])]
    split = h.make_tensor("widths", T.INT64, [2], [93, 444])
    nodes = [
        h.make_node("Split", ["obs", "widths"], ["proprio", "enc/obs_dict"], axis=1),
        *enc.graph.node,
        h.make_node(
            "Concat", ["proprio", "enc/encoded_tokens"], ["dec/obs_dict"], axis=1
        ),
    ]
    for name, shape in STATE.items():
        ins.append(value("state_" + name, shape))
        outs.append(value("next_" + name, shape))
        nodes.append(h.make_node("Identity", ["state_" + name], ["dec/" + name]))
    nodes.extend(dec.graph.node)
    nodes.append(h.make_node("Identity", ["dec/action"], ["action"]))
    for name in STATE:
        output = (
            "present_key_values" if name == "past_key_values" else "present_" + name
        )
        nodes.append(h.make_node("Identity", ["dec/" + output], ["next_" + name]))
    graph = h.make_graph(
        nodes,
        CONTRACT,
        ins,
        outs,
        [split, *enc.graph.initializer, *dec.graph.initializer],
    )
    model = h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 17)])
    h.set_model_props(model, {"contract": CONTRACT, "source": "GigaBrain-WBC-0.5"})
    onnx.checker.check_model(model)
    onnx.save(model, path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    export_gigabrain(args.output)
    print(args.output)
