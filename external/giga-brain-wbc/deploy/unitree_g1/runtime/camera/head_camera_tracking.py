"""PICO head-pose subscriber for the movable MuJoCo ego camera.

The G1 teleop adapter publishes a torso-relative head rotation on its existing
``manager_state`` ZMQ PUB socket.  This module consumes the latest sample and
applies it to a named MuJoCo camera without touching physics state.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
import zmq

POSE_HEADER_SIZE = 2048

_DTYPES = {
    "f32": np.dtype("<f4"),
    "f64": np.dtype("<f8"),
    "i32": np.dtype("<i4"),
    "i64": np.dtype("<i8"),
    "u8": np.dtype("u1"),
    "bool": np.dtype("?"),
}


def unpack_pose_fields(message: bytes, topic: str) -> dict[str, np.ndarray]:
    """Decode the self-describing binary format used by the G1 teleop adapter."""
    topic_bytes = topic.encode("utf-8")
    if not message.startswith(topic_bytes):
        raise ValueError(f"Expected topic {topic!r}")

    header_start = len(topic_bytes)
    header_end = header_start + POSE_HEADER_SIZE
    if len(message) < header_end:
        raise ValueError("PICO message is shorter than its JSON header")

    header_raw = message[header_start:header_end].split(b"\0", 1)[0]
    header = json.loads(header_raw.decode("utf-8"))
    offset = header_end
    result: dict[str, np.ndarray] = {}

    for field in header.get("fields", []):
        dtype_name = field["dtype"]
        if dtype_name not in _DTYPES:
            raise ValueError(f"Unsupported PICO field dtype: {dtype_name}")
        dtype = _DTYPES[dtype_name]
        shape = tuple(int(dim) for dim in field["shape"])
        count = math.prod(shape)
        field_end = offset + count * dtype.itemsize
        if field_end > len(message):
            raise ValueError(f"Truncated PICO field: {field['name']}")
        result[field["name"]] = (
            np.frombuffer(message[offset:field_end], dtype=dtype, count=count)
            .reshape(shape)
            .copy()
        )
        offset = field_end

    return result


class HeadCameraTracker:
    """Receive PICO head rotations and update one MuJoCo camera orientation."""

    def __init__(
        self,
        mj_model: Any,
        camera_name: str = "head_camera",
        host: str = "localhost",
        port: int = 5556,
        smoothing_time: float = 0.03,
        stale_timeout: float = 1.0,
    ):
        camera_id = mj_model.camera(camera_name).id
        self._model = mj_model
        self._camera_id = camera_id
        self._camera_name = camera_name
        self._base_quat = np.asarray(mj_model.cam_quat[camera_id], dtype=np.float64).copy()
        self._current_delta = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._smoothing_time = max(0.0, float(smoothing_time))
        self._stale_timeout = max(0.0, float(stale_timeout))
        self._last_update_monotonic: float | None = None
        self._last_warning_monotonic = 0.0
        self._last_reset_counter: int | None = None
        self._last_elastic_counter: int | None = None
        self._pending_reset = False
        self._pending_elastic_toggles = 0

        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.SUB)
        self._socket.setsockopt_string(zmq.SUBSCRIBE, "manager_state")
        self._socket.setsockopt(zmq.CONFLATE, 1)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.connect(f"tcp://{host}:{port}")
        print(
            f"Head camera tracking enabled: {camera_name} <- "
            f"tcp://{host}:{port}/manager_state"
        )

    def _receive_latest(self) -> dict[str, np.ndarray] | None:
        latest = None
        while True:
            try:
                latest = self._socket.recv(zmq.NOBLOCK)
            except zmq.Again:
                break

        if latest is None:
            return None

        return unpack_pose_fields(latest, topic="manager_state")

    @staticmethod
    def _read_counter(fields: dict[str, np.ndarray], name: str) -> int | None:
        value = fields.get(name)
        if value is None or value.size != 1:
            return None
        return int(np.asarray(value).reshape(-1)[0])

    def _update_command_counters(self, fields: dict[str, np.ndarray]) -> None:
        reset_counter = self._read_counter(fields, "sim_reset_counter")
        if reset_counter is not None:
            if (
                self._last_reset_counter is not None
                and reset_counter > self._last_reset_counter
            ):
                self._pending_reset = True
            self._last_reset_counter = reset_counter

        elastic_counter = self._read_counter(fields, "sim_elastic_toggle_counter")
        if elastic_counter is not None:
            if (
                self._last_elastic_counter is not None
                and elastic_counter > self._last_elastic_counter
            ):
                self._pending_elastic_toggles += (
                    elastic_counter - self._last_elastic_counter
                )
            self._last_elastic_counter = elastic_counter

    @staticmethod
    def _read_head_orientation(
        fields: dict[str, np.ndarray],
    ) -> np.ndarray | None:
        value = fields.get("head_orientation")
        if value is None or value.size != 4:
            return None
        quat = np.asarray(value, dtype=np.float64).reshape(4)
        norm = np.linalg.norm(quat)
        if not np.isfinite(norm) or norm < 1e-6:
            return None
        return quat / norm

    def consume_sim_commands(self) -> tuple[bool, int]:
        """Return and clear reliable one-shot simulator commands."""
        reset = self._pending_reset
        elastic_toggles = self._pending_elastic_toggles
        self._pending_reset = False
        self._pending_elastic_toggles = 0
        return reset, elastic_toggles

    def update(self) -> bool:
        """Poll once and apply the newest orientation. Returns True on new data."""
        now = time.monotonic()
        try:
            fields = self._receive_latest()
        except (ValueError, json.JSONDecodeError) as exc:
            if now - self._last_warning_monotonic >= 2.0:
                print(f"Warning: invalid PICO head-pose message: {exc}")
                self._last_warning_monotonic = now
            return False

        if fields is not None:
            self._update_command_counters(fields)
            target = self._read_head_orientation(fields)
        else:
            target = None

        if target is None:
            if (
                self._last_update_monotonic is not None
                and self._stale_timeout > 0
                and now - self._last_update_monotonic > self._stale_timeout
                and now - self._last_warning_monotonic >= 2.0
            ):
                print(
                    f"Warning: no PICO head pose for "
                    f"{now - self._last_update_monotonic:.1f}s; "
                    f"holding {self._camera_name} at its last orientation"
                )
                self._last_warning_monotonic = now
            return False

        if self._last_update_monotonic is None or self._smoothing_time == 0:
            filtered = target
        else:
            dt = max(0.0, now - self._last_update_monotonic)
            alpha = 1.0 - math.exp(-dt / self._smoothing_time)
            if np.dot(self._current_delta, target) < 0:
                target = -target
            filtered = (1.0 - alpha) * self._current_delta + alpha * target
            filtered /= np.linalg.norm(filtered)

        self._current_delta = filtered
        self._last_update_monotonic = now

        # Both inputs and MuJoCo use scalar-first quaternions.
        delta_rot = Rotation.from_quat(filtered, scalar_first=True)

        # ── 2‑DOF head camera (yaw + pitch only, like the real G1) ──────────
        # The PICO→Robot coordinate transform Q maps:
        #   Unity Y (up)      → Robot Z (up)       → yaw axis  ✓
        #   Unity X (right)   → Robot -X            → roll axis  ✗ (should be pitch)
        #   Unity Z (forward) → Robot Y (left)      → pitch axis ✗ (should be roll)
        # Because of this, the head-orientation delta quaternion encodes
        # the operator's *pitch* in its X component and *roll* in its Y
        # component — the two are swapped relative to a standard camera
        # gimbal.  We decompose into extrinsic ZYX Euler angles, remap the
        # axes, keep only yaw (Z) and pitch (Y), and discard roll.
        euler = delta_rot.as_euler("zyx")  # [yaw (Z), pitch (Y), roll (X)]
        rz, ry, rx = float(euler[0]), float(euler[1]), float(euler[2])

        # Remap: PICO X rotation (rx) is really pitch; PICO Y rotation (ry)
        # is really roll (discarded).  Both axes need sign correction so
        # that the operator turning left / looking up maps correctly.
        yaw = rz           # ← sign-corrected
        pitch = rx         # ← swap X→Y, sign-corrected

        # Rebuild a 2-DOF delta with intrinsic ZY order: yaw around body Z
        # first, then pitch around the *new* body Y (natural camera gimbal).
        delta_2dof = Rotation.from_euler("ZY", [yaw, pitch])

        # Pre-multiply: world-frame head delta applied on top of the
        # camera's original mounting orientation (from the MJCF).
        camera_rotation = delta_2dof * Rotation.from_quat(
            self._base_quat, scalar_first=True
        )
        self._model.cam_quat[self._camera_id] = camera_rotation.as_quat(
            scalar_first=True
        )
        return True

    def close(self) -> None:
        self._socket.close()
        self._context.term()
