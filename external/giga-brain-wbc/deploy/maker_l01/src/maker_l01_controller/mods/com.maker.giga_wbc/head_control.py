"""Validated PICO head references, separate from the 29-joint model contract."""

from __future__ import annotations

import time

import numpy as np


class HeadReference:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._target: np.ndarray | None = None
        self._received_at = 0.0
        self._frame_index: int | None = None

    def update(self, fields: dict[str, np.ndarray]) -> None:
        try:
            target = np.asarray(fields["head_joint_pos"], dtype=np.float32)
            indices = np.asarray(fields["frame_indices"]).reshape(-1)
            stamp = float(np.asarray(fields["head_received_monotonic"]).reshape(-1)[0])
            if (
                target.shape != (len(indices), 2)
                or not len(indices)
                or not np.isfinite(target).all()
                or not np.isfinite(stamp)
                or stamp <= 0.0
                or stamp > time.monotonic()
            ):
                raise ValueError("invalid head reference")
            index = int(indices[-1])
        except (KeyError, ValueError, TypeError, IndexError, OverflowError):
            self.reset()
            return
        # Duplicate packets must not refresh the head watchdog.
        if index == self._frame_index:
            return
        self._target = target[-1].copy()
        self._frame_index = index
        self._received_at = stamp

    def target(self, timeout_s: float) -> np.ndarray | None:
        if self._target is None or not 0.0 <= time.monotonic() - self._received_at <= timeout_s:
            return None
        return self._target.copy()
