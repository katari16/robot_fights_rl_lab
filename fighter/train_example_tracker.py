"""Fit a small, deliberately simple student from simulated GigaBrain demonstrations."""

import argparse
from pathlib import Path

import numpy as np

from fighter.trackers import CONTRACT, OBS_WIDTH, observation
from fighter.world import World


def collect():
    world = World(robot_model="boxing_agile", robot_contacts=False)
    obs, actions = [], []
    for seed, load in enumerate((0, 35, 60, 90)):
        for skill, clip in world.clips.items():
            world.reset(
                separation=1.65, yaw=-np.pi / 2, parallel=True, actuator_seed=seed
            )
            for i in range(2):
                world.command(i, skill)
            force = np.array([[1.0, 0, 0], [-1.0, 0, 0]]) * load
            if seed == 2:
                force = force[:, [1, 0, 2]]
            for tick in range(max(150, len(clip["joint_pos"])) + 50):
                for i, c in enumerate(world.controllers):
                    obs.append(
                        observation(
                            c,
                            world.data.qpos[36 * i : 36 * i + 36],
                            world.data.qvel[35 * i : 35 * i + 35],
                            world.data.qacc[35 * i : 35 * i + 35],
                        )[0]
                    )
                world.step(force if 70 <= tick < 80 else None)
                actions.extend(c.last_action.copy() for c in world.controllers)
            print(seed, skill, len(actions), flush=True)
    return np.array(obs, np.float32), np.array(actions, np.float32)


def fit(x, y, out):
    import onnx
    import torch
    from onnx import TensorProto as T
    from onnx import helper as h
    from onnx import numpy_helper
    from torch import nn

    torch.manual_seed(7)
    # Stabilize scaling of nearly constant inputs and limit feedback off distribution.
    mean = x.mean(axis=0)
    inv = 1 / np.maximum(x.std(axis=0), 0.15)
    features = torch.tensor(np.clip((x - mean) * inv, -5, 5))
    targets = torch.tensor(y)
    net = nn.Sequential(
        nn.Linear(OBS_WIDTH, 128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.SiLU(),
        nn.Linear(128, 29),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    for epoch in range(100):
        for batch in torch.randperm(len(x)).split(512):
            diff = net(features[batch]) - targets[batch]
            loss = diff.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    print(
        "Training action RMSE",
        float((net(features) - targets).detach().square().mean().sqrt()),
    )
    # Export just the fixed-size inference graph, including feature normalization.
    tensors = []

    def constant(name, a):
        tensors.append(numpy_helper.from_array(np.asarray(a, np.float32), name))
        return name

    nodes = [
        h.make_node("Sub", ["obs", constant("mean", mean)], ["centered"]),
        h.make_node("Mul", ["centered", constant("scale", inv)], ["z"]),
        h.make_node("Clip", ["z", constant("low", -5), constant("high", 5)], ["x"]),
    ]
    src = "x"
    for i, layer in enumerate(net):
        dst = "action" if i == len(net) - 1 else f"h{i}"
        if isinstance(layer, nn.Linear):
            w = constant(f"W{i}", layer.weight.detach().numpy().T)
            b = constant(f"B{i}", layer.bias.detach().numpy())
            nodes.append(h.make_node("Gemm", [src, w, b], [dst]))
        else:
            nodes.extend(
                [
                    h.make_node("Sigmoid", [src], [dst + "s"]),
                    h.make_node("Mul", [src, dst + "s"], [dst]),
                ]
            )
        src = dst
    graph = h.make_graph(
        nodes,
        "G1 student",
        [h.make_tensor_value_info("obs", T.FLOAT, [1, OBS_WIDTH])],
        [h.make_tensor_value_info("action", T.FLOAT, [1, 29])],
        tensors,
    )
    model = h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 17)])
    h.set_model_props(
        model, {"contract": CONTRACT, "source": "GigaBrain simulation student"}
    )
    onnx.checker.check_model(model)
    onnx.save(model, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("fighter/output/eval-examples/student.onnx")
    )
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    x, y = collect()
    fit(x, y, args.output)
    print(args.output)
