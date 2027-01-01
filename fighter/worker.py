"""Run one submitted policy at a time outside the simulator process."""

import select
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from fighter.trackers import MAX_BYTES, OBS_WIDTH


class Worker:
    """The child owns recurrent state. Only observation and action bytes cross the pipe."""

    mode = "controller"
    width = OBS_WIDTH

    def __init__(self, raw):
        if not 0 < len(raw) <= MAX_BYTES:
            raise ValueError("Choose one ONNX file up to 64 MiB")
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-I",
                str(Path(__file__).with_name("onnx_worker.py").resolve()),
                str(self.width),
                self.mode,
            ],
            cwd="/",
            env={
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self.watchdog = threading.Timer(150, self.proc.kill)
        self.watchdog.daemon = True
        self.watchdog.start()
        self.requests = 0
        try:
            self.send(len(raw).to_bytes(4, "little"))
            self.send(raw)
            self.reply(b"O", 2, 30)
        except BaseException:
            self.close()
            raise

    def send(self, data):
        view = memoryview(data)
        while view:
            try:
                view = view[self.proc.stdin.write(view) :]
            except BrokenPipeError as exc:
                raise ValueError(
                    "Model worker stopped. Check Linux seccomp and model limits."
                ) from exc

    def reply(self, tag, size, timeout):
        deadline = time.monotonic() + timeout

        def read(n):
            if not select.select(
                [self.proc.stdout], [], [], max(0, deadline - time.monotonic())
            )[0]:
                raise ValueError("Model worker timed out")
            b = self.proc.stdout.read(n)
            if not b:
                raise ValueError(
                    "Model worker stopped. Check Linux seccomp and model limits."
                )
            return b

        header = read(1)
        if header == b"E":
            raise ValueError(read(256).decode("ascii", "replace").strip())
        if header != tag:
            raise ValueError("Unexpected model worker response")
        data = read(size)
        while len(data) < size:
            data += read(size - len(data))
        return data

    def reset(self):
        self.send(b"R")

    def predict(self, obs, side):
        if (
            obs.shape != (1, OBS_WIDTH)
            or obs.dtype != np.float32
            or not np.isfinite(obs).all()
        ):
            raise ValueError("Invalid policy observation")
        self.send((b"0", b"1")[side] + obs.tobytes())
        action = np.frombuffer(self.reply(b"A", 116, 2), np.float32)
        if not np.isfinite(action).all() or np.max(np.abs(action)) > 100:
            raise ValueError("Invalid controller action")
        self.requests += 1
        return action

    def close(self):
        self.watchdog.cancel()
        self.proc.kill()
        self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class PlannerWorker(Worker):
    """Eight independent recurrent states, one for each simultaneous bout."""

    mode = "planner"
    width = 223
    worlds = 8

    def predict(self, obs, mask):
        data = np.column_stack((obs, mask)).astype("<f4", copy=False)
        if (
            obs.shape != (self.worlds, self.width)
            or mask.shape != (self.worlds, 33)
            or not np.isfinite(data).all()
        ):
            raise ValueError("Invalid planner observations or mask")
        self.send(b"P" + data.tobytes())
        logits = np.frombuffer(
            self.reply(b"A", self.worlds * 33 * 4, 2), "<f4"
        ).reshape(self.worlds, 33)
        if (
            not np.isfinite(logits).all()
            or np.abs(logits).max() > 1e6
            or not mask.any(1).all()
        ):
            raise ValueError("Invalid planner logits or empty mask")
        self.requests += 1
        return np.where(mask, logits, -np.inf).argmax(1)
