"""Timestamped full-body PICO references, without independent root filtering.

PICO uses Unity XYZ / XYZW. Keep this representation on the wire; convert
all bodies together to GMR's Z-up frame at the retargeting boundary.
"""

from collections import deque

import numpy as np

REFERENCE_STEP_NS = 20_000_000
REFERENCE_WINDOW = 11


def validated_body_pose(value):
    pose = np.array(value, dtype=np.float64, copy=True)
    if pose.shape != (24, 7) or not np.isfinite(pose).all():
        raise ValueError("PICO body pose must be finite (24,7) XYZ/XYZW")
    norms = np.linalg.norm(pose[:, 3:], axis=1)
    if np.any(norms < 1e-6):
        raise ValueError("PICO body pose contains a zero quaternion")
    pose[:, 3:] /= norms[:, None]
    return pose


def _interpolate(previous, current, alpha):
    pose = np.empty_like(current)
    pose[:, :3] = previous[:, :3] + alpha * (current[:, :3] - previous[:, :3])
    q0, q1 = previous[:, 3:], current[:, 3:].copy()
    dots = np.sum(q0 * q1, axis=1)
    q1[dots < 0] *= -1
    dots = np.clip(np.abs(dots), 0.0, 1.0)
    theta = np.arccos(dots)
    curved = dots < 0.9995
    quat = (1.0 - alpha) * q0 + alpha * q1
    if np.any(curved):
        angle = theta[curved]
        quat[curved] = (
            np.sin((1.0 - alpha) * angle)[:, None] * q0[curved]
            + np.sin(alpha * angle)[:, None] * q1[curved]
        ) / np.sin(angle)[:, None]
    pose[:, 3:] = quat / np.linalg.norm(quat, axis=1)[:, None]
    return pose


class PicoBodyResampler:
    """Interpolate every tracked body onto one physical 50 Hz timeline.

    Never extrapolate or integrate root velocity. Irregular 33/40/50 Hz input
    therefore has the same displacement per second. Work is bounded to the
    latest 11 frames. A >0.5 s outage or a coordinate jump starts a new window;
    a 0.1 s packet gap alone does not freeze or reanchor motion.
    """

    def __init__(self):
        self.generation = -1
        self.reset()

    def reset(self):
        self.generation += 1
        self.previous = None
        self.previous_ns = None
        self.next_ns = None
        self.next_index = 0
        self.frames = deque(maxlen=REFERENCE_WINDOW)
        self.reset_reason = None

    def push(self, timestamp_ns, value):
        pose = validated_body_pose(value)
        stamp = int(timestamp_ns)
        if stamp <= 0:
            raise ValueError("PICO timestamp_ns must be positive")
        self.reset_reason = None
        if self.previous_ns == stamp:
            return []
        if self.previous_ns is not None:
            dt = (stamp - self.previous_ns) * 1e-9
            displacement = pose[0, :3] - self.previous[0, :3]
            # Unity Y is vertical. Reject tracking jumps, not ordinary walking.
            jump = dt > 0 and (
                np.linalg.norm(displacement[[0, 2]]) > max(0.25, 3.0 * dt)
                or abs(displacement[1]) > max(0.20, 2.0 * dt)
            )
            if dt <= 0 or dt > 0.5 or jump:
                self.reset()
                self.reset_reason = f"timestamp gap={dt:.3f}s, tracking_jump={jump}"
        if self.previous_ns is None:
            self.previous, self.previous_ns = pose, stamp
            self.next_ns = stamp + REFERENCE_STEP_NS
            self.frames.append((0, stamp, pose.copy()))
            self.next_index = 1
            return [self.frames[-1]]

        pending = max(0, (stamp - self.next_ns) // REFERENCE_STEP_NS + 1)
        if pending > REFERENCE_WINDOW:
            skipped = pending - REFERENCE_WINDOW
            self.next_ns += skipped * REFERENCE_STEP_NS
            self.next_index += skipped
        emitted = []
        while self.next_ns <= stamp:
            alpha = (self.next_ns - self.previous_ns) / (stamp - self.previous_ns)
            frame = (self.next_index, self.next_ns, _interpolate(self.previous, pose, alpha))
            self.frames.append(frame)
            emitted.append(frame)
            self.next_ns += REFERENCE_STEP_NS
            self.next_index += 1
        self.previous, self.previous_ns = pose, stamp
        return emitted

    def window(self):
        if len(self.frames) != REFERENCE_WINDOW:
            return None
        return {
            "body_poses": np.asarray([frame[2] for frame in self.frames], dtype=np.float32),
            "sample_times_ns": np.asarray([frame[1] for frame in self.frames], dtype=np.int64),
            "frame_index": np.asarray([frame[0] for frame in self.frames], dtype=np.int64),
            "source_generation": np.asarray([self.generation], dtype=np.int64),
        }
