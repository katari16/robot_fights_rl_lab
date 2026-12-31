"""The five reported benchmark metrics, averaged equally over trajectories."""
from collections.abc import Sequence

import numpy as np

METRICS = ("mpkpe_mm", "root_vel_mm_s", "root_pos_mm", "jerk_rad_s3")


def summarize_metrics(motions: Sequence[dict]) -> dict:
    if not motions:
        raise ValueError("Cannot summarize an empty motion list")
    successful = sum(bool(motion["success"]) for motion in motions)
    return {
        "num_motions": len(motions),
        "num_successful": successful,
        "success_rate": successful / len(motions),
        **{name: float(np.mean([motion[name] for motion in motions])) for name in METRICS},
    }


def format_summary_lines(summary: dict) -> list[str]:
    return [
        f"Results ({summary['num_motions']} trajectories)",
        f"MPKPE: {summary['mpkpe_mm']:.3f} mm",
        f"RootVel: {summary['root_vel_mm_s']:.3f} mm/s",
        f"RootPos: {summary['root_pos_mm']:.3f} mm",
        f"Success Rate: {100 * summary['success_rate']:.2f}% " f"({summary['num_successful']}/{summary['num_motions']})",
        f"Jerk: {summary['jerk_rad_s3']:.3f} rad/s^3",
    ]
