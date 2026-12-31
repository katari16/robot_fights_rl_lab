"""State-based skill selection in the GigaBrain contact arena."""

import json
import math

RUNS = ("ppo", "doubleq", "paired")
TARGET_SECONDS = 52 * 3600


def finished(store, method, target=TARGET_SECONDS):
    """Require the active work and its final export before opening the holdout."""
    root = store / method
    try:
        row = json.loads((root / "complete.json").read_text())
        elapsed = float(row["active_seconds"])
        return (
            row["method"] == method
            and math.isfinite(elapsed)
            and elapsed >= target
            and row["step"] > 0
            and row["bouts"] > 0
            and (root / f"step_{row['step']:06}.npz").stat().st_size > 0
        )
    except (FileNotFoundError, KeyError, ValueError, TypeError):
        return False


def training_complete(store):
    return all(finished(store, method) for method in RUNS)
