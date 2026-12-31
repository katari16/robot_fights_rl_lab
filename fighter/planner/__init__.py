"""State based planning in two-G1 MuJoCo Warp worlds."""

from pathlib import Path

STORE = Path(__file__).resolve().parents[1] / "output/planner"
CLIPS = (
    "hold",
    "guard",
    "left_punch",
    "right_punch",
    "right_kick",
    "step_forward",
    "step_back",
    "turn_left",
    "turn_right",
    "step_left",
    "step_right",
)

ACTIONS = (
    "continue",
    "neutral",
    "forward",
    "backward",
    "strafe_left",
    "strafe_right",
    "turn_left",
    "turn_right",
    "forward_left",
    "forward_right",
    "backward_left",
    "backward_right",
    "strafe_left_turn_left",
    "strafe_left_turn_right",
    "strafe_right_turn_left",
    "strafe_right_turn_right",
    "left_side_kick",
    "left_front_kick",
    "right_front_kick",
    "right_knee",
    "left_hook",
    "left_jab",
    "double_uppercut",
    "right_hook",
    "right_jab",
    "jab_uppercut",
    "six_punch",
    "run_punch",
    "double_jab",
    "hooks",
    "hook_jab",
    "double_hook",
    "guard",
)
SCHEMA = "rsl.g1.privileged.v1"
