"""L01 PICO button state machine; independent of SDK and ROS."""

import time

import numpy as np

from .messages import build_command_message, pack_pose_message
from .streamers import StreamMode

PICO_BODY_SAMPLE_MAX_AGE_SECONDS = 0.5
PICO_BODY_WAIT_LOG_SECONDS = 5.0
MANAGER_POLL_PERIOD_SECONDS = 0.01


class L01TeleopManager:
    """Preserve L01 calibration, mode transitions, and data-before-command ordering."""

    def __init__(self, socket, reader, three_point, pose_streamer, planner_streamer):
        self.socket = socket
        self.reader = reader
        self.three_point = three_point
        self.pose_streamer = pose_streamer
        self.planner_streamer = planner_streamer
        self.current_mode = StreamMode.OFF
        self.vr3pt_parent_mode = StreamMode.PLANNER
        self.calibration_requested = False
        self.last_calibration_wait_log = None
        self.prev_ax_pressed = False
        self.prev_by_pressed = False
        self.prev_start_combo = False
        self.prev_left_axis_click = False

    def tick(self):
        (a_pressed, b_pressed, x_pressed, y_pressed) = self.reader.get_abxy_buttons()
        left_menu_button = self.reader.get_left_menu_button()
        (left_axis_click, _) = self.reader.get_axis_clicks()
        ax_pressed = a_pressed and x_pressed
        by_pressed = b_pressed and y_pressed
        start_combo = a_pressed and b_pressed and x_pressed and y_pressed
        new_mode = self.current_mode
        if self.current_mode == StreamMode.OFF:
            if start_combo and (not self.prev_start_combo):
                self.calibration_requested = True
                self.last_calibration_wait_log = None
                print("[Manager] ABXY accepted; calibration requested", flush=True)
            if self.calibration_requested:
                sample = self.reader.get_latest()
                sample_age = time.monotonic() - float(sample["timestamp_monotonic"]) if sample is not None else float("inf")
                fresh_sample = sample is not None and sample_age <= PICO_BODY_SAMPLE_MAX_AGE_SECONDS
                if fresh_sample:
                    if self.three_point.calibrate_now(sample["body_poses_np"]):
                        self.calibration_requested = False
                        new_mode = StreamMode.PLANNER
                else:
                    now = time.monotonic()
                    if self.last_calibration_wait_log is None or now - self.last_calibration_wait_log >= PICO_BODY_WAIT_LOG_SECONDS:
                        age_text = "not received" if sample is None else f"stale by {sample_age:.2f}s"
                        print(
                            f"[Manager] Calibration queued but PICO has no fresh body frame ({age_text}); enable Body Tracking and press Send in the headset app",
                            flush=True,
                        )
                        self.last_calibration_wait_log = now
                if self.calibration_requested and fresh_sample:
                    now = time.monotonic()
                    if self.last_calibration_wait_log is None or now - self.last_calibration_wait_log >= PICO_BODY_WAIT_LOG_SECONDS:
                        print("[Manager] Calibration frame was rejected; waiting for the next valid body frame", flush=True)
                        self.last_calibration_wait_log = now
        elif self.current_mode == StreamMode.PLANNER:
            if start_combo and (not self.prev_start_combo):
                new_mode = StreamMode.OFF
            elif ax_pressed and (not self.prev_ax_pressed):
                new_mode = StreamMode.POSE
            elif left_axis_click and (not self.prev_left_axis_click):
                new_mode = StreamMode.PLANNER_VR_3PT
        elif self.current_mode == StreamMode.POSE:
            if start_combo and (not self.prev_start_combo):
                new_mode = StreamMode.OFF
            elif ax_pressed and (not self.prev_ax_pressed):
                new_mode = StreamMode.PLANNER
            elif by_pressed and (not self.prev_by_pressed):
                new_mode = StreamMode.PLANNER_FROZEN_UPPER_BODY
            elif left_menu_button:
                new_mode = StreamMode.POSE_PAUSE
        elif self.current_mode == StreamMode.PLANNER_FROZEN_UPPER_BODY:
            if start_combo and (not self.prev_start_combo):
                new_mode = StreamMode.OFF
            elif by_pressed and (not self.prev_by_pressed):
                new_mode = StreamMode.POSE
            elif left_axis_click and (not self.prev_left_axis_click):
                new_mode = StreamMode.PLANNER_VR_3PT
        elif self.current_mode == StreamMode.POSE_PAUSE:
            if start_combo and (not self.prev_start_combo):
                new_mode = StreamMode.OFF
            elif not left_menu_button:
                new_mode = StreamMode.POSE
        elif self.current_mode == StreamMode.PLANNER_VR_3PT:
            if start_combo and (not self.prev_start_combo):
                new_mode = StreamMode.OFF
            elif left_axis_click and (not self.prev_left_axis_click):
                new_mode = self.vr3pt_parent_mode
            elif (ax_pressed and not self.prev_ax_pressed) or (by_pressed and not self.prev_by_pressed):
                new_mode = StreamMode.POSE
        if new_mode != self.current_mode:
            if self.current_mode == StreamMode.POSE:
                self.pose_streamer.on_mode_exit()
            if new_mode == StreamMode.PLANNER_VR_3PT:
                self.vr3pt_parent_mode = self.current_mode
                print(f"[Manager] VR_3PT parent: {self.vr3pt_parent_mode.name}")
            if new_mode == StreamMode.POSE:
                self.pose_streamer.reset_yaw()
            elif new_mode == StreamMode.PLANNER and self.current_mode != StreamMode.PLANNER_VR_3PT:
                self.planner_streamer.reset_yaw()
            elif new_mode == StreamMode.PLANNER_FROZEN_UPPER_BODY:
                if self.current_mode != StreamMode.PLANNER_VR_3PT:
                    self.planner_streamer.reset_yaw()
                self.planner_streamer.save_upper_body_position_target()
            elif new_mode == StreamMode.PLANNER_VR_3PT:
                self.planner_streamer.recalibrate_for_vr3pt()
        if new_mode == StreamMode.POSE:
            self.pose_streamer.run_once()
        elif new_mode == StreamMode.PLANNER or new_mode == StreamMode.PLANNER_FROZEN_UPPER_BODY or new_mode == StreamMode.PLANNER_VR_3PT:
            self.planner_streamer.run_once(new_mode)
        if new_mode != self.current_mode:
            if new_mode == StreamMode.OFF:
                self.socket.send(build_command_message(start=False, stop=True, planner=True))
            elif new_mode == StreamMode.PLANNER or new_mode == StreamMode.PLANNER_FROZEN_UPPER_BODY or new_mode == StreamMode.PLANNER_VR_3PT:
                self.socket.send(build_command_message(start=True, stop=False, planner=True))
            elif new_mode == StreamMode.POSE:
                self.socket.send(build_command_message(start=True, stop=False, planner=False))
            print(f"[Manager] StreamMode switch: {self.current_mode.name} -> {new_mode.name}")
            self.current_mode = new_mode
        self.socket.send(
            pack_pose_message(
                {
                    "stream_mode": np.array([self.current_mode.value], dtype=np.int32),
                    "calibration_ready": np.array([self.three_point.is_calibrated], dtype=bool),
                },
                topic="manager_state",
            )
        )
        self.prev_ax_pressed = ax_pressed
        self.prev_by_pressed = by_pressed
        self.prev_start_combo = start_combo
        self.prev_left_axis_click = left_axis_click
