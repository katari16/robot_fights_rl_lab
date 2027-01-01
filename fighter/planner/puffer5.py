"""Thin tensor interface to native PufferLib 5. One instance per process."""

import ctypes as C
from pathlib import Path

import numpy as np
import torch

from . import ACTIONS
from .build import LIB, REVISION, UPSTREAM

WIDTH = 223
METRICS = (
    "policy",
    "value",
    "entropy",
    "total",
    "old_kl",
    "kl",
    "clipfrac",
    "importance",
)
PARTS = ("weights", "momentum", "sampler", "counters", "carry")


class Trainer:
    def __init__(self, n, horizon=512, seed=419, epochs=16, learning_rate=0.0001):
        if (
            n < 16
            or n & (n - 1)
            or horizon < 4
            or horizon & (horizon - 1)
            or horizon > 512
            or epochs < 1
            or n * horizon * epochs >= 2**31
        ):
            raise ValueError(
                "Require power-of-two worlds >=16 and horizon 4..512 within the trainer step budget"
            )
        if not 0 < learning_rate <= 0.01:
            raise ValueError("Invalid starting learning rate")
        self.actions_registry = ACTIONS
        self.learning_rate = learning_rate
        if torch.cuda.current_device() != 0:
            raise ValueError("Select one GPU with CUDA_VISIBLE_DEVICES")
        self.lib = lib = C.CDLL(str(LIB))
        ptr, i = C.c_void_p, C.c_int
        lib.g1_create.argtypes = [C.c_char_p, i, i, i, i]
        lib.g1_create.restype = ptr
        lib.g1_forward.argtypes = [ptr, i, *([ptr] * 7)]
        lib.g1_train.argtypes = [ptr, ptr]
        lib.g1_state.argtypes = [ptr, i, ptr, i, i]
        lib.g1_state.restype = C.c_size_t
        self.n, self.horizon, self.seed, self.epoch = n, horizon, seed, 0
        self.p = lib.g1_create(
            bytes(UPSTREAM / "config/default.ini"), n, horizon, seed, epochs
        )
        if learning_rate != 0.0001:
            lib.g1_learning_rate.argtypes = [ptr, C.c_float]
            if lib.g1_learning_rate(self.p, learning_rate):
                raise RuntimeError("Cannot set PufferLib learning rate")
        self.epochs = epochs
        self.sizes = [lib.g1_state(self.p, j, None, 0, 0) for j in range(len(PARTS))]
        self.output = torch.empty((n, 34), device="cuda")
        self.actions = torch.empty(n, device="cuda")
        self.row = 0

    def forward(self, t, obs, reward, done, mask):
        if t != self.row or t >= self.horizon:
            raise ValueError("Incomplete or out of order PufferLib rollout")
        for a, shape, dtype in [
            (obs, (self.n, WIDTH), torch.float32),
            (reward, (self.n,), torch.float32),
            (done, (self.n,), torch.float32),
            (mask, (self.n, len(ACTIONS)), torch.uint8),
        ]:
            if (
                a.device != self.actions.device
                or a.dtype != dtype
                or a.shape != shape
                or not a.is_contiguous()
            ):
                raise ValueError(
                    f"Expected contiguous CUDA {dtype} {shape}, got {a.device} {a.dtype} {a.shape}"
                )
        rc = self.lib.g1_forward(
            self.p,
            t,
            obs.data_ptr(),
            reward.data_ptr(),
            done.data_ptr(),
            mask.data_ptr(),
            self.actions.data_ptr(),
            self.output.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"PufferLib forward failed ({rc})")
        self.row += 1
        return self.actions.long(), self.output[:, :33].masked_fill(
            ~mask.bool(), -torch.inf
        )

    def update(self):
        if self.row != self.horizon:
            raise ValueError("Require one complete horizon")
        metrics = np.zeros(len(METRICS), np.float32)
        rc = self.lib.g1_train(self.p, metrics.ctypes.data)
        if rc or not np.isfinite(metrics).all():
            raise RuntimeError(f"PufferLib train failed ({rc}), {metrics}")
        self.row = 0
        self.epoch += 1
        return dict(zip(METRICS, metrics.tolist(), strict=True))

    def state(self):
        result = {}
        for j, key in enumerate(PARTS):
            data = np.empty(self.sizes[j], np.uint8)
            if self.lib.g1_state(self.p, j, data.ctypes.data, 0, 0) != data.size:
                raise RuntimeError(f"Cannot save {key}")
            result[key] = data
        return result

    def restore(self, state, epoch):
        for j, key in enumerate(PARTS):
            data = state[key]
            if (
                data.shape != (self.sizes[j],)
                or data.dtype != np.uint8
                or not data.flags.c_contiguous
            ):
                raise ValueError(f"Incompatible {key}")
            if self.lib.g1_state(self.p, j, data.ctypes.data, 1, epoch) != data.size:
                raise RuntimeError(f"Cannot restore {key}")
        self.epoch, self.row = epoch, 0

    def save(self, path):
        if self.row:
            raise ValueError("Save between rollouts")
        state = self.state()
        for key in ("weights", "momentum"):
            if not np.isfinite(state[key].view(np.float32)).all():
                raise FloatingPointError(key)
        tmp = Path(path).with_suffix(".tmp")
        with tmp.open("wb") as out:
            np.savez(
                out,
                revision=REVISION,
                learning_rate=self.learning_rate,
                actions=self.actions_registry,
                worlds=self.n,
                horizon=self.horizon,
                seed=self.seed,
                epochs=self.epochs,
                epoch=self.epoch,
                **state,
            )
        tmp.replace(path)

    def load(self, path):
        with np.load(path, allow_pickle=False) as data:
            if (
                float(data.get("learning_rate", 0.0001)) != self.learning_rate
                or int(data["epochs"]) != self.epochs
                or str(data["revision"]) != REVISION
                or tuple(data["actions"]) != self.actions_registry
                or (int(data["worlds"]), int(data["horizon"]), int(data["seed"]))
                != (self.n, self.horizon, self.seed)
            ):
                raise ValueError("Incompatible PufferLib checkpoint")
            self.restore(data, int(data["epoch"]))
