"""Dex3 open/close targets matching the original PICO trigger mapping."""

import numpy as np

_LEFT_CLOSED = np.array([0.0, 0.7, 0.7, -1.0, -1.5, -1.0, -1.5], dtype=np.float32)

def hand_targets(left_trigger: float, right_trigger: float) -> tuple[np.ndarray, np.ndarray]:
    """Trigger > 0.5 closes that hand; otherwise all seven targets are zero."""
    left = _LEFT_CLOSED.copy() if left_trigger > 0.5 else np.zeros(7, dtype=np.float32)
    right = -_LEFT_CLOSED if right_trigger > 0.5 else np.zeros(7, dtype=np.float32)
    return left, right
