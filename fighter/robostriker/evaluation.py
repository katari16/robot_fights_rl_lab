"""Summaries that do not overcount fast-resetting environments."""

import math


def first_bouts(records):
    result = {}
    for record in records:
        result.setdefault(record["env"], record)
    return list(result.values())


def summarize(records, candidate_side=0):
    records = first_bouts(records)
    n = len(records)
    outcome = [r["outcome_A"] for r in records]
    if candidate_side:
        outcome = [{"win": "loss", "loss": "win", "draw": "draw"}[v] for v in outcome]
    counts = {k: outcome.count(k) for k in ("win", "draw", "loss")}
    steps = sum(r["steps"] for r in records)
    sums = [sum(r["sums"][candidate_side][k] for r in records) for k in range(6)]
    p = counts["win"] / n if n else 0
    z = 1.96
    center = (p + z*z/(2*n))/(1+z*z/n) if n else 0
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n) if n else 0
    hand_results = {}
    if records and all("hand_sums" in r for r in records):
        for i, hand in enumerate(("left", "right")):
            attempted, landed = [sum(r["hand_sums"][candidate_side][i][j] for r in records) for j in (0, 1)]
            hand_results[hand] = {"attempts": attempted, "landed": landed,
                                  "landing_rate": landed/attempted if attempted else None,
                                  "landed_per_second": landed/(steps*.02) if steps else None}
    return {"bouts": n, **counts, "win_rate": p if n else None, "hands": hand_results,
            "win_rate_wilson_95": [center-half, center+half] if n else None,
            "score": (counts["win"] + 0.5*counts["draw"])/n if n else None,
            "engagement_rate": sums[0]/steps if steps else None,
            "base_orientation_stability": sums[1]/steps if steps else None,
            "estimated_torque_mean_abs_change_Nm": sums[2]/steps if steps else None,
            "attempts": sums[3], "landed_attempts": sums[4],
            "local_landing_rate": sums[4]/sums[3] if sums[3] else None,
            "fall_rate": sum(r["termination"][candidate_side].get("falldone", False) for r in records)/n if n else None}
