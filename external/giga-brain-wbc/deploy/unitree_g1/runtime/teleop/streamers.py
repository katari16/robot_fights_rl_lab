"""Convert raw PICO frames into G1 pose and locomotion messages."""

from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from deploy.teleop.pico.protocol import PicoFrame
from .hands import hand_targets
from .locomotion import JOYSTICK_DEADZONE, LocomotionMode, YawAccumulator
from .messages import build_planner_message, pack_pose_message

class PoseStreamer:
    def __init__(self, socket, retargeter, *, target_fps=50, num_frames=10, record_dir=""):
        if target_fps != 50:
            raise ValueError("The G1 reference encoder expects 50 Hz pose frames")
        if num_frames < 1:
            raise ValueError("num_frames must be positive")
        self.socket = socket
        self.retargeter = retargeter
        self.num_frames = num_frames
        self.step_ns = int(1e9 / target_fps)
        self.heading_dt = 0.95 / target_fps  # Preserve the original joystick gain.
        self.yaw = YawAccumulator()
        self.record_dir = Path(record_dir) if record_dir else None
        if self.record_dir:
            self.record_dir.mkdir(parents=True, exist_ok=True)
        self.record_index = 0
        self.reset()

    def reset(self, *, reset_retargeter: bool = False):
        if reset_retargeter:
            self.retargeter.reset()
        self.frames = defaultdict(lambda: deque(maxlen=self.num_frames))
        self.previous_timestamp = None
        self.next_target_ns = None
        self.stream_id = None
        self.step = 0
        self.yaw.reset()

    def send(self, frame: PicoFrame) -> bool:
        if self.stream_id != frame.stream_id:
            self.reset()
            self.stream_id = frame.stream_id
        stamp = frame.timestamp_ns
        if self.previous_timestamp is None:
            self.previous_timestamp = stamp
            self.next_target_ns = stamp
            return False
        if stamp <= self.previous_timestamp:
            return False
        self.next_target_ns = max(self.next_target_ns, self.previous_timestamp)
        if self.next_target_ns > stamp:
            return False

        root_pos, root_quat, joints = self.retargeter.retarget(frame.body_poses)
        for key, value in (("body_pos_w", root_pos), ("body_quat_w", root_quat),
                           ("joint_pos", joints), ("frame_index", self.step)):
            self.frames[key].append(value)
        self.yaw.update(frame.axes[2], self.heading_dt)
        left, right = hand_targets(*frame.triggers)
        ready = len(self.frames["frame_index"]) == self.num_frames
        if ready:
            data = {name: np.stack(values) for name, values in self.frames.items()}
            data.update(
                frame_index=np.asarray(self.frames["frame_index"], dtype=np.int64),
                left_hand_joints=left, right_hand_joints=right,
                # This is the adapter's local receive clock, not a remote host's clock.
                timestamp_monotonic=np.array([frame.received_monotonic], dtype=np.float64),
                heading_increment=np.array([self.yaw.yaw_angle_change()], dtype=np.float32),
            )
            self.socket.send(pack_pose_message(data))
            if self.record_dir:
                np.savez_compressed(self.record_dir / f"pose_{self.record_index:06d}.npz", **data)
                self.record_index += 1
        self.step += 1
        self.previous_timestamp = stamp
        self.next_target_ns += self.step_ns
        return ready

class PlannerStreamer:
    def __init__(self, socket, *, poll_hz=20):
        self.socket = socket
        self.dt = 1.0 / poll_hz
        self.mode = LocomotionMode.IDLE
        self.yaw = YawAccumulator()
        self.prev_ab = self.prev_xy = False
        self.last_send = float("-inf")

    def reset(self):
        self.yaw.reset()
        self.last_send = float("-inf")

    def send(self, frame: PicoFrame, now: float) -> bool:
        ab = frame.pressed("A") and frame.pressed("B")
        xy = frame.pressed("X") and frame.pressed("Y")
        if ab and not self.prev_ab:
            self.mode = LocomotionMode(min(LocomotionMode.INJURED_WALK, self.mode + 1))
        if xy and not self.prev_xy:
            self.mode = LocomotionMode(max(LocomotionMode.IDLE, self.mode - 1))
        self.prev_ab, self.prev_xy = ab, xy
        if now - self.last_send < self.dt:
            return False
        lx, ly, rx, _ = frame.axes
        facing = self.yaw.update(rx, self.dt)
        raw_mag = np.clip(np.hypot(lx, ly), 0.0, 1.0)
        if raw_mag < JOYSTICK_DEADZONE:
            mag, speed, mode = 0.0, -1.0, LocomotionMode.IDLE
        else:
            mag = min(1.0, (raw_mag - JOYSTICK_DEADZONE) / (1.0 - JOYSTICK_DEADZONE))
            mode = self.mode
            speed = {LocomotionMode.SLOW_WALK: 0.1 + 0.5 * mag,
                     LocomotionMode.WALK: -1.0, LocomotionMode.RUN: 1.5 + 3 * mag}.get(mode, mag)
        local = np.array([-lx, ly]) * (mag / raw_mag if raw_mag > 0.0 else 0.0)
        movement_xy = np.array([[-facing[1], facing[0]], [facing[0], facing[1]]]) @ local
        left, right = hand_targets(*frame.triggers)
        self.socket.send(build_planner_message(
            mode.value, [*movement_xy, 0.0], facing, speed=speed,
            left_hand_position=left, right_hand_position=right,
        ))
        self.last_send = now
        return True
