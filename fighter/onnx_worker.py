"""Private, resource-limited ONNX process. Only fixed-size float buffers cross back."""

import ctypes
import math
import os
import re
import resource
import sys

import numpy as np
import onnx
import onnxruntime as ort


def restrict():
    # The Linux worker has already imported its libraries. Allow no opens, network,
    # exec, new processes or threads once it starts reading the submission.
    resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (90, 92))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    errno_access = 0x00050000 | 13
    allow = 0x7FFF0000
    ctx = ctypes.c_void_p(lib.seccomp_init(errno_access))
    if not ctx.value:
        raise RuntimeError("Cannot initialize seccomp")
    allowed = """read write readv writev close fstat lseek brk mmap mmap2 munmap mprotect
        madvise mremap futex futex_time64 getpid gettid getuid geteuid sched_getaffinity
        sched_yield clock_gettime clock_nanosleep gettimeofday getrandom rt_sigaction
        rt_sigprocmask rt_sigreturn sigaltstack uname sysinfo getrusage exit exit_group"""
    for name in allowed.split():
        nr = lib.seccomp_syscall_resolve_name(name.encode())
        if nr >= 0 and lib.seccomp_rule_add(ctx, allow, nr, 0):
            raise RuntimeError("Cannot configure seccomp")
    if lib.seccomp_load(ctx):
        raise RuntimeError("Cannot enable seccomp")


def session(raw, width, planner=False):
    model = onnx.load_model_from_string(raw)
    g = model.graph
    if (
        not g.node
        or len(g.node) > 4096
        or model.functions
        or model.training_info
        or g.sparse_initializer
    ):
        raise ValueError("Expected a single, self-contained inference graph")
    for node in g.node:
        if (
            node.domain not in ("", "ai.onnx")
            or node.op_type
            in (
                "Scan",
                "Loop",
                "If",
                "Dropout",
                "Multinomial",
                "Bernoulli",
                "SequenceMap",
            )
            or node.op_type.startswith("Random")
        ):
            raise ValueError(
                "Use deterministic standard ONNX operators without control flow"
            )
        for a in node.attribute:
            if a.type not in (1, 2, 3, 4, 6, 7, 8):
                raise ValueError("Nested graphs and complex attributes are unsupported")
            if a.HasField("t") and (a.t.external_data or a.t.data_location):
                raise ValueError("External tensors are unsupported")
    if any(t.external_data or t.data_location for t in g.initializer):
        raise ValueError("Embed all tensors in one ONNX file")

    def shapes(values):
        result = {}
        for v in values:
            t = v.type.tensor_type
            dims = tuple(d.dim_value for d in t.shape.dim)
            if (
                t.elem_type != onnx.TensorProto.FLOAT
                or not dims
                or len(dims) > 8
                or min(dims) < 1
            ):
                raise ValueError(
                    "Use fixed float32 inputs and outputs with batch size one"
                )
            result[v.name] = dims
        return result

    inputs, outputs = shapes(g.input), shapes(g.output)
    if planner:
        if (
            inputs.pop("obs", None) != (1, width)
            or inputs.pop("mask", None) != (1, 33)
            or outputs.pop("logits", None) != (1, 33)
        ):
            raise ValueError(
                "Expected planner obs [1, 223], mask [1, 33] and logits [1, 33]. Joint controllers use the balance evaluator."
            )
    elif inputs.pop("obs", None) != (1, width) or outputs.pop("action", None) != (
        1,
        29,
    ):
        raise ValueError(
            f"Expected obs [1, {width}] and action [1, 29]. See the controller contract."
        )
    if len(inputs) > 8 or any(
        not re.fullmatch(r"state_[A-Za-z0-9_]{1,48}", k) for k in inputs
    ):
        raise ValueError("Memory input names must start with state_")
    if (
        outputs != {"next_" + k[6:]: v for k, v in inputs.items()}
        or sum(map(math.prod, inputs.values())) > 524288
    ):
        raise ValueError(
            "Memory needs matching next_ outputs and at most 524288 floats"
        )
    onnx.checker.check_model(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.log_severity_level = 4
    s = ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])
    return s, inputs


def main():
    width = int(sys.argv[1])
    restrict()
    src, dest = sys.stdin.buffer, sys.stdout.buffer
    size = int.from_bytes(src.read(4), "little")
    if not 0 < size <= 64 * 1024**2:
        raise ValueError("Invalid ONNX file size")
    planner = sys.argv[2:] == ["planner"]
    worlds = 8 if planner else 2
    s, shapes = session(src.read(size), width, planner)
    keys = ["logits" if planner else "action", *("next_" + k[6:] for k in shapes)]

    def reset():
        return {k: np.zeros(v, np.float32) for k, v in shapes.items()}

    def predict(obs, mem, mask=None):
        feeds = {"obs": obs, **mem}
        if planner:
            feeds["mask"] = np.ones((1, 33), np.float32) if mask is None else mask
        out = s.run(keys, feeds)
        if any(
            a.dtype != np.float32 or a.shape != shape or not np.isfinite(a).all()
            for a, shape in zip(
                out, [(1, 33 if planner else 29), *shapes.values()], strict=True
            )
        ):
            raise ValueError("Invalid or nonfinite model output")
        limit = 1000000 if planner else 100
        if np.max(np.abs(out[0])) > limit:
            raise ValueError(f"Action exceeds the numerical guard of {limit}")
        mem.update(zip(shapes, out[1:], strict=True))
        return out[0].tobytes()

    zero = np.zeros((1, width), np.float32)
    if predict(zero, reset()) != predict(zero, reset()):
        raise ValueError("Repeated inference after reset must be deterministic")
    dest.write(b"OK\n")
    dest.flush()
    memory = [reset() for _ in range(worlds)]
    while op := src.read(1):
        if op == b"R":
            memory = [reset() for _ in range(worlds)]
            continue
        if planner:
            if op != b"P":
                raise ValueError("Unknown planner request")
            block = np.frombuffer(
                src.read(worlds * (width + 33) * 4), dtype="<f4"
            ).reshape(worlds, 1, width + 33)
            actions = b"".join(
                predict(row[:, :width], mem, row[:, width:])
                for row, mem in zip(block, memory, strict=True)
            )
        else:
            obs = np.frombuffer(src.read(width * 4), dtype=np.float32).reshape(1, width)
            actions = predict(obs, memory[int(op)])
        dest.write(b"A" + actions)
        dest.flush()


if __name__ == "__main__":
    try:
        main()
        # All replies were flushed. Skip library teardown under the syscall filter.
        os._exit(0)
    except Exception as exc:  # noqa: BLE001 - contain parser and runtime errors at the pipe boundary
        msg = (
            str(exc)
            if type(exc) in (ValueError, RuntimeError)
            else "Cannot read this ONNX graph. Check its format and opset."
        )
        sys.stdout.buffer.write(
            b"E" + msg.replace("\n", " ")[:220].encode("ascii", "replace") + b"\n"
        )
        sys.stdout.buffer.flush()
        os._exit(1)
