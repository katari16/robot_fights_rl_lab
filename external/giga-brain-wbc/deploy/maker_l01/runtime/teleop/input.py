"""Adapt the shared raw PicoFrame protocol to the L01 streamers."""

import time

from deploy.teleop.pico.protocol import PicoFrame


class PicoFrameInput:
    """Retain the latest body sample without refreshing its age on duplicate input."""

    def __init__(self):
        self.frame = None
        self.sample = None
        self.fps = 0.0

    def accept(self, frame: PicoFrame) -> bool:
        """Return True when a sender restart requires a new reference window."""
        previous = self.frame
        restarted = previous is not None and (frame.stream_id != previous.stream_id or frame.timestamp_ns < previous.timestamp_ns)
        if previous is not None and not restarted and frame.timestamp_ns == previous.timestamp_ns:
            return False
        dt = (frame.timestamp_ns - previous.timestamp_ns) * 1e-9 if previous and not restarted else 0.0
        if restarted:
            self.fps = 0.0
        if dt > 0:
            self.fps = 1.0 / dt if self.fps == 0 else 0.9 * self.fps + 0.1 / dt
        self.frame = frame
        self.sample = {
            "body_poses_np": frame.body_poses.copy(),
            "timestamp_realtime": time.time(),
            "timestamp_monotonic": frame.received_monotonic or time.monotonic(),
            "timestamp_ns": frame.timestamp_ns,
            "dt": dt,
            "fps": self.fps,
        }
        return restarted

    def get_latest(self):
        return self.sample

    def get_time_stamp_ns(self):
        return self.frame.timestamp_ns if self.frame is not None else None

    def get_abxy_buttons(self):
        return tuple(self.frame.pressed(name) if self.frame else False for name in ("A", "B", "X", "Y"))

    def get_left_menu_button(self):
        return self.frame is not None and self.frame.pressed("left_menu")

    def get_axis_clicks(self):
        return tuple(self.frame.pressed(name) if self.frame else False for name in ("left_stick", "right_stick"))

    def get_controller_axes(self):
        return self.frame.axes if self.frame is not None else (0.0, 0.0, 0.0, 0.0)
