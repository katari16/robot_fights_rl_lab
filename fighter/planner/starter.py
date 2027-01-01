"""Generate two editable ONNX challengers. Run with Python, numpy and onnx."""

from pathlib import Path

import numpy as np
from onnx import TensorProto, helper, numpy_helper


def starter(style):
    # Score each command independently. The server will mask illegal commands too.
    priorities = {
        "jab": [6, 7, 21, 2],
        "mixed": [6, 7, 19, 18, 30, 27, 2],
    }[style]
    weights = np.zeros((223, 33), dtype=np.float32)
    bias = np.zeros(33, dtype=np.float32)
    for rank, action in enumerate(reversed(priorities), 1):
        bias[action] = rank
    # In open space, turn towards the opponent using relative lateral position.
    weights[207, 6] = 4
    weights[207, 7] = -4
    # Prefer advancing if the range exceeds 0.70 m.
    weights[208, 2] = 8
    bias[2] = bias[priorities[-2]] - 8 * 0.35

    def value(name, width):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, width])

    graph = helper.make_graph(
        [
            helper.make_node("Gemm", ["obs", "W", "b"], ["scores"]),
            helper.make_node("Add", ["scores", "mask"], ["logits"]),
        ],
        style,
        [value("obs", 223), value("mask", 33)],
        [value("logits", 33)],
        [numpy_helper.from_array(weights, "W"), numpy_helper.from_array(bias, "b")],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    ).SerializeToString()


if __name__ == "__main__":
    for style in ("jab", "mixed"):
        Path(style + ".onnx").write_bytes(starter(style))
