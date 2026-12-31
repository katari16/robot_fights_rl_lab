"""Record progress locally even when an external review cannot reach this host."""

import json
import time

from fighter.league import RUNS, TARGET_SECONDS


def record(store, now):
    """The supervisor holds its lock. Skip intervals with incomplete telemetry."""
    folder = store / "reviews"
    folder.mkdir(exist_ok=True)
    name = time.strftime("local_%Y%m%dT%H%M%SZ.json", time.gmtime(now))
    if (store / "STOP").exists():
        return
    logs = sorted(folder.glob("local_*.json"))
    previous = json.loads(logs[-1].read_text()) if logs else {}
    if previous and now - previous["timestamp"] < 3 * 3600:
        return

    def read(key):
        return json.loads((store / (key + ".json")).read_text())

    try:
        board = read("board")
        cross = read("crossplay")
        progress = {name: read(name + "/status") for name in RUNS}
    except FileNotFoundError:
        return
    if set(board["best"]) != set(RUNS):
        return
    current = {row["player"] for row in board["best"].values()}
    if not cross or {m[k] for m in cross for k in ("first", "second")} != current:
        return
    training = {}
    flags = []
    for method, row in progress.items():
        before = previous.get("training", {}).get(method, {})
        seconds = row["active_seconds"]
        training[method] = {
            "active_seconds": seconds,
            "bouts": row["bouts"],
            "added_bouts": row["bouts"] - before["bouts"] if before else None,
            "best": board["best"][method]["score"],
            "tuning": row.get("tuning", {}),
            "counter_score": row.get("opponent_scores", {}).get("counter"),
        }
        if before and seconds < TARGET_SECONDS and seconds <= before["active_seconds"]:
            flags.append(method + " did not advance")
    bouts = sum(r["bouts"] for r in cross)
    draws = sum(r["draws"] for r in cross)
    if draws >= 0.9 * bouts:
        flags.append(
            "At least 90% of matches between the selected learners ended in draws"
        )
    if previous.get("leader") == board["leader"]:
        flags.append("The development leader is unchanged")
    if (store / "publish.enabled").exists():
        report = store / "reports" / "results.json"
        if not report.exists() or now - report.stat().st_mtime > 5400:
            flags.append("Local publication snapshot is over 90 minutes old or absent")
    counters = read("counters") if (store / "counters.json").exists() else {}
    review = {
        "timestamp": int(now),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        "training": training,
        "leader": board["leader"],
        "draws": draws,
        "crossplay_bouts": bouts,
        "opening_rounds": counters.get("rounds", 0),
        "retained": len(counters.get("archive", [])),
        "flags": flags,
    }
    for method in ("timing", "followup", "balance"):
        if (store / method / "status.json").is_file():
            status = read(method + "/status")
            keys = (
                ("trials", "control_ticks", "step")
                if method == "balance"
                else ("bouts", "comparisons", "step")
            )
            review[method] = {k: status[k] for k in keys}
            if status["step"] <= previous.get(method, {}).get("step", 0):
                flags.append(method.capitalize() + " learner did not advance")
    path = folder / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(review, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    print("Local progress review", name, flags, flush=True)
    return review
