#!/usr/bin/env python3
"""Forward calibrated L01 PICO windows to the ROS controller's reference stream."""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import rclpy
import zmq
from rclpy.node import Node

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from deploy.maker_l01.runtime.teleop.messages import pack_pose_message


def _load_mod_module(name):
    mod_root = Path(__file__).resolve().parents[1] / "src/maker_l01_controller/mods/com.maker.giga_wbc"
    package_name = "_l01_giga_wbc_mod"
    if package_name not in sys.modules:
        package = ModuleType(package_name)
        package.__path__ = [str(mod_root)]
        sys.modules[package_name] = package
    return importlib.import_module(f"{package_name}.{name}")


gmr_adapter = _load_mod_module("gmr_adapter")
reference_protocol = _load_mod_module("reference_protocol")

PICO_HOST = "127.0.0.1"
PICO_PORT = 5556
PICO_TOPIC = "pose"
PICO_STALE_SECONDS = 0.2
SMPL_REF_HOST = reference_protocol.SMPL_REF_HOST
SMPL_REF_PORT = reference_protocol.SMPL_REF_PORT
SMPL_REF_TOPIC = reference_protocol.SMPL_REF_TOPIC

DEFAULT_RATE_HZ = 50.0
POSE_STREAM_MODE = 1
READY_CONSECUTIVE_MESSAGES = 3


BRIDGE_DEFAULTS: dict[str, object] = {
    "pico_host": PICO_HOST,
    "pico_port": PICO_PORT,
    "pico_topic": PICO_TOPIC,
    "out_host": SMPL_REF_HOST,
    "out_port": SMPL_REF_PORT,
    "out_topic": SMPL_REF_TOPIC,
    "rate_hz": DEFAULT_RATE_HZ,
    "stale_warning_seconds": PICO_STALE_SECONDS,
}


class PicoSourceReadinessGate:
    """Require calibrated POSE metadata and progressing, finite raw frames."""

    def __init__(self, required_consecutive: int = READY_CONSECUTIVE_MESSAGES):
        self.required_consecutive = max(1, int(required_consecutive))
        self.reset()

    def reset(self) -> None:
        self.streak = 0
        self.last_frame_index: int | None = None
        self.last_message_mono: float | None = None
        self.last_ready_mono: float | None = None

    def observe(
        self,
        fields: dict[str, np.ndarray],
        now_mono: float,
        stale_seconds: float,
    ) -> bool:
        if (
            self.last_message_mono is not None
            and now_mono - self.last_message_mono > stale_seconds
        ):
            self.reset()
        self.last_message_mono = now_mono

        frame_index: int | None = None
        try:
            mode = int(np.asarray(fields["stream_mode"]).reshape(-1)[-1])
            calibrated = bool(np.asarray(fields["calibration_ready"]).reshape(-1)[-1])
            frame_index = int(np.asarray(fields["frame_index"]).reshape(-1)[-1])
            required = ("body_poses", "sample_times_ns", "source_generation")
            finite = all(
                np.asarray(fields[name]).size > 0
                and np.isfinite(np.asarray(fields[name])).all()
                for name in required
            )
        except (KeyError, TypeError, ValueError, IndexError):
            mode, calibrated, finite = -1, False, False

        source_valid = mode == POSE_STREAM_MODE and calibrated and finite
        if (
            source_valid
            and frame_index is not None
            and self.last_frame_index is not None
            and frame_index < self.last_frame_index
        ):
            # PICO restarts its frame counter when a new POSE session starts.
            # Treat the first lower-index packet as frame one of that session;
            # otherwise the gate would wait for the counter to overtake the
            # previous session before live references could become ready again.
            self.streak = 0
            self.last_frame_index = None
            self.last_ready_mono = None

        progressing = frame_index is not None and (
            self.last_frame_index is None or frame_index > self.last_frame_index
        )
        if frame_index is not None and (
            self.last_frame_index is None or frame_index > self.last_frame_index
        ):
            self.last_frame_index = frame_index
        if source_valid and progressing:
            self.streak += 1
        else:
            self.streak = 0
            self.last_ready_mono = None
        ready = self.streak >= self.required_consecutive
        if ready:
            self.last_ready_mono = now_mono
        return ready

    def is_fresh(self, now_mono: float, stale_seconds: float) -> bool:
        return (
            self.streak >= self.required_consecutive
            and self.last_message_mono is not None
            and self.last_ready_mono is not None
            and now_mono - self.last_ready_mono <= stale_seconds
        )


def _build_raw_pico_reference(
    fields: dict[str, np.ndarray],
    received_monotonic: float,
) -> dict[str, np.ndarray]:
    indices = np.asarray(fields["frame_index"], dtype=np.int64).reshape(-1)
    window = gmr_adapter.validate_pico_window(
        gmr_adapter.PicoReferenceWindow(
            body_poses=fields["body_poses"],
            sample_times_ns=fields["sample_times_ns"],
            frame_indices=indices,
            reference_indices=indices[1:],
            source_id="pico",
            received_monotonic=received_monotonic,
        )
    )
    generation = np.asarray(
        fields["source_generation"], dtype=np.int64
    ).reshape(-1)
    if generation.shape != (1,) or generation[0] < 0:
        raise ValueError("invalid raw PICO source_generation")

    reference = {
        "body_poses": np.ascontiguousarray(window.body_poses),
        "sample_times_ns": np.ascontiguousarray(window.sample_times_ns),
        "frame_indices": np.ascontiguousarray(window.frame_indices),
        "reference_indices": np.ascontiguousarray(window.reference_indices),
        "source_generation": generation,
        "reference_dt_s": np.asarray([0.02], dtype=np.float32),
        "source_ready": np.asarray([True], dtype=bool),
        "source_stream_mode": np.asarray([POSE_STREAM_MODE], dtype=np.int32),
        "source_calibration_ready": np.asarray([True], dtype=bool),
        "source_received_monotonic": np.asarray(
            [received_monotonic], dtype=np.float64
        ),
    }
    head = np.asarray(fields.get("head_joint_pos", []), dtype=np.float32)
    if head.shape == (11, 2) and np.isfinite(head).all():
        reference["head_joint_pos"] = np.ascontiguousarray(head)
        reference["head_received_monotonic"] = np.asarray(
            [received_monotonic], dtype=np.float64
        )
    return reference


def _validated_params(raw: dict[str, object]) -> dict[str, object]:
    unknown = set(raw) - set(BRIDGE_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown GIGA_WBC bridge params: {sorted(unknown)}")
    params = {
        name: raw.get(name, default) for name, default in BRIDGE_DEFAULTS.items()
    }
    for name in ("pico_host", "pico_topic", "out_host", "out_topic"):
        if not isinstance(params[name], str) or not params[name]:
            raise ValueError(f"{name} must be a non-empty string")
    for name in ("pico_port", "out_port"):
        value = params[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 1 <= value <= 65535
        ):
            raise ValueError(f"{name} must be an integer from 1 to 65535")
    for name in ("rate_hz", "stale_warning_seconds"):
        value = params[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or value <= 0
        ):
            raise ValueError(f"{name} must be greater than zero")
    return params


class SmplRefBridgeNode(Node):
    """Non-blocking ROS node owned by the framework's shared executor."""

    def __init__(self, params=None):
        params = _validated_params(params or {})
        super().__init__("giga_wbc_smpl_ref_bridge")

        self._pico_topic = str(params["pico_topic"])
        self._out_topic = str(params["out_topic"])
        self._stale_seconds = float(params["stale_warning_seconds"])
        self._source_gate = PicoSourceReadinessGate()
        self._pending_fields: dict[str, np.ndarray] | None = None
        self._last_received_mono: float | None = None
        self._stream_active = False
        self._received = 0
        self._skipped = 0
        self._stale_was_reported = False
        self._stream_state: str | None = None
        self._closed = False

        self._zmq_context = zmq.Context()
        self._sub = self._zmq_context.socket(zmq.SUB)
        self._sub.setsockopt(zmq.LINGER, 0)
        self._sub.setsockopt(zmq.RCVHWM, 1)
        self._sub.setsockopt_string(zmq.SUBSCRIBE, self._pico_topic)
        self._pico_endpoint = f"tcp://{params['pico_host']}:{params['pico_port']}"
        self._sub.connect(self._pico_endpoint)

        self._pub = self._zmq_context.socket(zmq.PUB)
        self._pub.setsockopt(zmq.LINGER, 0)
        self._pub.setsockopt(zmq.SNDHWM, 2)
        self._out_endpoint = f"tcp://{params['out_host']}:{params['out_port']}"
        try:
            self._pub.bind(self._out_endpoint)
            self._timer = self.create_timer(1.0 / float(params["rate_hz"]), self._tick)
        except Exception:
            self._sub.close(linger=0)
            self._pub.close(linger=0)
            self._zmq_context.term()
            super().destroy_node()
            raise

        self.get_logger().info(
            f"GIGA_WBC bridge SUB {self._pico_endpoint} topic='{self._pico_topic}', "
            f"PUB {self._out_endpoint} topic='{self._out_topic}', "
            f"rate={float(params['rate_hz']):g}Hz"
        )

    def _drain_input(self) -> None:
        while True:
            try:
                message = self._sub.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                return
            try:
                fields = reference_protocol.decode_message(message, self._pico_topic)
            except (KeyError, TypeError, ValueError) as exc:
                self._skipped += 1
                self.get_logger().warning(f"skipped malformed PICO packet: {exc}")
                continue
            if fields is None:
                continue
            received_mono = time.monotonic()
            self._pending_fields = (
                fields
                if self._source_gate.observe(
                    fields,
                    received_mono,
                    self._stale_seconds,
                )
                else None
            )
            self._last_received_mono = received_mono
            self._stale_was_reported = False
            self._received += 1

    def _tick(self) -> None:
        if self._closed:
            return
        self._drain_input()
        now = time.monotonic()
        reference = None
        if self._pending_fields is not None and self._source_gate.is_fresh(
            now, self._stale_seconds
        ):
            try:
                reference = _build_raw_pico_reference(self._pending_fields, now)
                self._stream_active = True
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                self._skipped += 1
                self._stream_active = False
                self._source_gate.reset()
                self.get_logger().warning(f"skipped invalid PICO pose: {exc}")
            self._pending_fields = None

        if reference is not None:
            try:
                self._pub.send(
                    pack_pose_message(reference, topic=self._out_topic, version=5),
                    flags=zmq.NOBLOCK,
                )
            except zmq.Again:
                self._skipped += 1

        input_age = (
            now - self._last_received_mono
            if self._last_received_mono is not None
            else float("inf")
        )
        if (
            self._last_received_mono is not None
            and input_age > self._stale_seconds
            and not self._stale_was_reported
        ):
            self.get_logger().warning(
                "PICO pose input stale; "
                f"age_ms={input_age * 1000.0:.0f} received={self._received}. "
                "Live smpl_ref publication stopped; policy uses idle reference."
            )
            self._stale_was_reported = True
            self._stream_active = False

        current_state = (
            "streaming"
            if self._source_gate.is_fresh(now, self._stale_seconds)
            and self._stream_active
            else "stale" if self._stale_was_reported else "waiting"
        )
        if current_state == self._stream_state:
            return
        self._stream_state = current_state
        if current_state == "waiting":
            self.get_logger().info(
                "waiting for calibrated, fresh PICO pose frames; "
                f"received={self._received} skipped={self._skipped}"
            )
        elif current_state == "streaming" and reference is not None:
            frame_index = int(reference["frame_indices"][-1])
            self.get_logger().info(
                "PICO stream ready; "
                f"frame={frame_index} "
                f"input_age_ms={input_age * 1000.0:.0f}"
            )

    def destroy_node(self):
        if not self._closed:
            self._closed = True
            if hasattr(self, "_timer"):
                self.destroy_timer(self._timer)
            for name, close_resource in (
                ("PICO subscriber", lambda: self._sub.close(linger=0)),
                ("smpl_ref publisher", lambda: self._pub.close(linger=0)),
                ("ZMQ context", self._zmq_context.term),
            ):
                try:
                    close_resource()
                except Exception as exc:
                    self.get_logger().warning(f"failed to close {name}: {exc}")
        return super().destroy_node()

def main() -> int:
    rclpy.init()
    node = SmplRefBridgeNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
