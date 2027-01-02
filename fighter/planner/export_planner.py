"""Export a trusted Combat 33 PufferLib 5 planner for the ONNX challenge."""

import argparse
from pathlib import Path

import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper

from .puffer5 import REVISION, WIDTH
from .repertoire import COMMANDS


def export(path):
    # This layout is specific to the two 256-wide MinGRU layers in bridge.cu.
    with np.load(path, allow_pickle=False) as data:
        if str(data["revision"]) != REVISION or tuple(data["actions"]) != COMMANDS:
            raise ValueError("Expected this project's PufferLib 5 Combat 33 registry")
        flat = data["weights"].view("<f4")
        if flat.shape != (459008,) or not np.isfinite(flat).all():
            raise ValueError("Invalid native weight buffer")
    enc, dec, first, second = np.split(
        flat, [223 * 256, (223 + 34) * 256, (223 + 34 + 768) * 256]
    )
    constants = []
    nodes = []

    def const(name, value):
        constants.append(numpy_helper.from_array(np.asarray(value, np.float32), name))
        return name

    def op(name, kind, *inputs):
        nodes.append(helper.make_node(kind, list(inputs), [name]))
        return name

    def value(name, width):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, width])

    inputs = [value("obs", WIDTH), value("mask", 33)]
    outputs = [value("logits", 33)]
    x = op("encoded", "MatMul", "obs", const("encoder", enc.reshape(256, WIDTH).T))
    const("zero", 0)
    const("half", 0.5)
    for i, layer in enumerate((first, second)):

        def step(name, kind, *args, layer_id=i):
            return op(name + str(layer_id), kind, *args)

        state = f"state_{i}"
        inputs.append(value(state, 256))
        outputs.append(value(f"next_{i}", 256))
        w = const(f"layer{i}", layer.reshape(768, 256).T)
        combined = step("combined", "MatMul", x, w)
        h, z, p = (f"{prefix}{i}" for prefix in ("h", "z", "p"))
        nodes.append(helper.make_node("Split", [combined], [h, z, p], axis=1))
        candidate = step(
            "candidate",
            "Where",
            step("positive", "GreaterOrEqual", h, "zero"),
            step("shift", "Add", h, "half"),
            step("low", "Sigmoid", h),
        )
        delta = step("dh", "Sub", candidate, state)
        new = step(
            "next_",
            "Add",
            state,
            step("update", "Mul", step("gate", "Sigmoid", z), delta),
        )
        diff = step("dx", "Sub", new, x)
        x = step(
            "out", "Add", x, step("blend", "Mul", step("project", "Sigmoid", p), diff)
        )
    # Drop the critic. The host applies the legal mask after inference.
    op("logits", "MatMul", x, const("actor", dec.reshape(34, 256)[:33].T))
    graph = helper.make_graph(nodes, "g1_combat33", inputs, outputs, constants)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    )
    checker.check_model(model)
    return model.SerializeToString()


def parity(path, raw):
    """Check all logits and both recurrent outputs against a native rollout."""
    import onnxruntime as ort
    import torch

    from .arena import gpu
    from .evaluate import weights
    from .puffer5 import Trainer

    session = ort.InferenceSession(raw, providers=["CPUExecutionProvider"])
    feeds = {f"state_{i}": np.zeros((1, 256), np.float32) for i in range(2)}
    feeds["mask"] = np.ones((1, 33), np.float32)
    rng = np.random.default_rng(3498)
    maximum = 0
    with gpu():
        trainer = Trainer(16, horizon=64)
        trainer.actions_registry = COMMANDS
        weights(trainer, path)
        zeros = torch.zeros(16, device="cuda")
        mask = torch.ones((16, 33), device="cuda", dtype=torch.uint8)
        for t in range(64):
            obs = rng.normal(0, 0.4, (16, WIDTH)).astype("f4")
            _, logits = trainer.forward(
                t, torch.as_tensor(obs, device="cuda"), zeros, zeros, mask
            )
            expected = trainer.state()["carry"].view("f4").reshape(2, 16, 256)
            predicted, *states = session.run(None, {"obs": obs[:1], **feeds})
            for i, state in enumerate(states):
                feeds[f"state_{i}"] = state
                np.testing.assert_allclose(state, expected[i, :1], atol=5e-5, rtol=1e-4)
            ref = logits[:1].cpu().numpy()
            np.testing.assert_allclose(predicted, ref, atol=5e-5, rtol=1e-4)
            maximum = max(maximum, float(np.abs(predicted - ref).max()))
    return maximum


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    raw = export(args.checkpoint)
    if args.verify:
        print("Maximum native logit difference", parity(args.checkpoint, raw))
    args.output.write_bytes(raw)
