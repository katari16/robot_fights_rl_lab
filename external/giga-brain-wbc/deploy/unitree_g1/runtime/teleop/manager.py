"""G1-specific button mapping and pose/planner state transitions."""

from enum import Enum

import numpy as np

from deploy.teleop.pico.protocol import PicoFrame
from .button_chords import AXChordResolver, SingleDoubleClickResolver
from .head_camera import HeadCameraPose
from .messages import build_command_message, pack_pose_message

class Mode(Enum):
    OFF = "off"
    PLANNER = "planner"
    POSE = "pose"
    POSE_PAUSE = "pose_pause"

class G1TeleopManager:
    def __init__(self, socket, pose_streamer, planner_streamer):
        self.socket = socket
        self.pose = pose_streamer
        self.planner = planner_streamer
        self.mode = Mode.OFF
        self.head = HeadCameraPose()
        self.ax_chord = AXChordResolver(grace_s=0.12)
        self.right_stick = SingleDoubleClickResolver(double_click_s=0.35)
        self.prev_start_combo = False
        self.sim_reset_counter = self.sim_elastic_toggle_counter = 0

    def process(self, frame: PicoFrame, now: float) -> bool:
        """Process a fresh frame. Return False after the operator's stop chord."""
        a, b, x, y = (frame.pressed(name) for name in ("A", "B", "X", "Y"))
        start = a and b and x and y
        ax = self.ax_chord.update(a_pressed=a, b_pressed=b, x_pressed=x, y_pressed=y, now=now)
        click = self.right_stick.update(pressed=frame.pressed("right_stick"), now=now)
        if click == "double":
            self.sim_reset_counter += 1
        elif click == "single":
            self.sim_elastic_toggle_counter += 1

        new_mode = self.mode
        if self.mode == Mode.OFF:
            if start and not self.prev_start_combo:
                new_mode = Mode.PLANNER
                self.head.recenter(frame.body_poses)
        elif self.mode == Mode.PLANNER:
            if start and not self.prev_start_combo:
                new_mode = Mode.OFF
            elif ax:
                new_mode = Mode.POSE
        elif self.mode == Mode.POSE:
            if start and not self.prev_start_combo:
                new_mode = Mode.OFF
            elif ax:
                new_mode = Mode.PLANNER
            elif frame.pressed("left_menu"):
                new_mode = Mode.POSE_PAUSE
        elif self.mode == Mode.POSE_PAUSE:
            if start and not self.prev_start_combo:
                new_mode = Mode.OFF
            elif not frame.pressed("left_menu"):
                new_mode = Mode.POSE

        changed = new_mode != self.mode
        if changed:
            if self.mode == Mode.POSE:
                self.pose.reset()
            if new_mode == Mode.POSE:
                # AX starts a new IK session; menu pause/resume keeps the
                # continuous solution and only resets the publishing buffer.
                self.pose.reset(reset_retargeter=self.mode == Mode.PLANNER)
            elif new_mode == Mode.PLANNER:
                self.planner.reset()

        # Publish reference data before the corresponding control command.
        if new_mode == Mode.POSE:
            self.pose.send(frame)
        elif new_mode == Mode.PLANNER:
            self.planner.send(frame, now)

        if changed and new_mode != Mode.POSE_PAUSE:
            self.socket.send(build_command_message(
                start=new_mode != Mode.OFF, stop=new_mode == Mode.OFF,
                planner=new_mode != Mode.POSE,
            ))
        if changed:
            print(f"[G1 teleop] {self.mode.value} -> {new_mode.value}")
        self.mode = new_mode
        self.prev_start_combo = start

        state = {
            "sim_reset_counter": np.array([self.sim_reset_counter], dtype=np.int64),
            "sim_elastic_toggle_counter": np.array([self.sim_elastic_toggle_counter], dtype=np.int64),
        }
        orientation = self.head.update(frame.body_poses)
        if orientation is not None:
            state["head_orientation"] = orientation
        self.socket.send(pack_pose_message(state, topic="manager_state", version=1))
        return not (changed and new_mode == Mode.OFF)
