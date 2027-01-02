"""Resume one bounded, isolated skill experiment per invocation on this machine."""

import argparse
import fcntl
import json
import subprocess
import sys
import time

from fighter.specialists.train import atomic_json

from .boxing import DATA
from .skill_search import ROOT, SKILLS, VERSION, regressions, stopped, verified_stage
from .supervise import ROOT as PROJECT
from .supervise import baseline_running, budget


def read(path):
    return json.loads(path.read_text())


def parent_for(previous):
    """Match the revised control first, then improve on our last qualified parent."""
    baseline = read(DATA / "combat33_revised/step_000032.json")["controls"]
    best = {k: baseline[k]["match_score"] for k in ("greedy", "sample")}
    parent = None
    for row in previous:
        score = row.get("match_score", {})
        if (
            row["accepted"]
            and all(score.get(k, -1) >= v for k, v in best.items())
            and any(score[k] > v for k, v in best.items())
        ):
            parent = row
            best = {k: score[k] for k in best}
    return parent


def plan(number, past):
    skill = SKILLS[(number - 1) % len(SKILLS)]
    previous = [r for r in past if r["skill"] == skill and r["version"] == VERSION]
    parent = parent_for(previous)
    stale = len(previous) - (previous.index(parent) + 1 if parent else 0)
    # After an unsuccessful search, try a tighter local fit then a wider restart.
    scale = (0.12, 0.06, 0.2, 0.08, 0.28)[stale % 5]
    start = parent["candidate"] if parent else None
    # Explore around a promising rejection on local steps only. The comparison
    # still uses the last admitted motion. Never give a rejected clip to PPO.
    recent = previous[-min(stale, 5) :] if stale else []
    improved = [
        r
        for r in recent
        if "rows" in r
        and (
            r["rows"][-1]["passed"] > r["rows"][-2]["passed"]
            or (
                r["rows"][-1]["passed"] == r["rows"][-2]["passed"]
                and r["changes"][-1]["delta_ns"] > 0
            )
        )
    ]
    focus = None
    if scale < 0.1 and improved:
        focus = max(
            improved,
            key=lambda r: (r["rows"][-1]["passed"], r["changes"][-1]["delta_ns"]),
        )
        start = focus["candidate"]
    return {
        "version": VERSION,
        "number": number,
        "skill": skill,
        "seed": 7100000 + 3 * number,
        "scale": scale,
        "support": not skill.endswith("hook"),
        "pitch": bool(previous) and not skill.endswith("hook"),
        "center": start,
        "explore_cycle": focus["number"] if focus else None,
        "parent": parent["candidate"] if parent else None,
        "parent_cycle": parent["number"] if parent else None,
    }


def emit(state, **info):
    atomic_json(ROOT / "status.json", {"state": state, "utc": time.time(), **info})


def run(folder, stage, module, args, lock, limit=900):
    if stopped():
        raise InterruptedError("paused")
    if baseline_running() or not budget():
        raise InterruptedError("waiting for resources")
    started = time.monotonic()
    info = {"cycle": int(folder.name), "stage": stage}
    emit("running", **info)
    # Inherit the lock so a supervisor crash cannot start a second GPU worker.
    with (folder / (stage + ".log")).open("a") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "fighter.planner." + module, *map(str, args)],
            cwd=PROJECT,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=(lock.fileno(),),
        )
        try:
            while proc.poll() is None:
                elapsed = time.monotonic() - started
                emit("running", pid=proc.pid, elapsed=round(elapsed), **info)
                if stopped():
                    raise InterruptedError("paused")
                if elapsed > limit:
                    raise TimeoutError(stage)
                time.sleep(5)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        if proc.returncode:
            raise RuntimeError(f"{stage} exited with code {proc.returncode}")


def training(folder, lock):
    """Only newly admitted skills get a separate PufferLib run and fixed panel."""
    train = folder / "policy"
    dev = folder / "dev_policy"
    last = train / "step_000032.npz"
    if not last.exists():
        run(
            folder,
            "train",
            "train",
            [
                "--combat",
                "--revised",
                "--skill-trial",
                int(folder.name),
                "--run",
                train,
                "--worlds",
                256,
                "--horizon",
                256,
                "--epochs",
                32,
                "--round-ticks",
                600,
                "--learning-rate",
                0.001,
            ],
            lock,
            2700,
        )
    panel = dev / last.with_suffix(".json").name
    if not panel.exists():
        run(folder, "evaluate", "spar", ["--out", dev, last], lock)
    if not (folder / "sample.mp4").exists():
        run(
            folder,
            "replay",
            "spar_video",
            [panel, "--mode", "sample", "--out", folder / "sample.mp4"],
            lock,
        )
    result = read(panel)
    return {k: result["controls"][k]["match_score"] for k in ("sample", "greedy")}


def cycle(folder, lock):
    cfg = read(folder / "plan.json")
    for stage in ("screen", "confirm", "admission"):
        if not (folder / (stage + ".json")).exists():
            run(folder, stage, "skill_search", [folder, stage], lock)
        result = verified_stage(folder, stage)
        if stage == "screen":
            screen = result
        if stage == "confirm":
            confirm = result
            if not confirm["eligible"]:
                break
    if screen["params"][screen["best"]] != confirm["params"][-1]:
        raise ValueError("Wrong candidate confirmed")
    failed = []
    if confirm["eligible"]:
        failed = regressions(cfg["skill"], result, read(DATA / "combat_revised.json"))
    accepted = bool(confirm["eligible"] and not failed)
    summary = {
        **cfg,
        "candidate": confirm["params"][-1],
        "accepted": accepted,
        "decision": "train" if accepted else "admission" if failed else "confirmation",
        "failed_commands": failed,
        "rows": confirm["rows"],
        "changes": confirm["changes"],
    }
    if accepted:
        summary["match_score"] = training(folder, lock)
        previous = (
            [read(folder.parent / f"{cfg['parent_cycle']:06d}" / "result.json")]
            if cfg["parent_cycle"]
            else []
        )
        summary["parent_eligible"] = parent_for([*previous, summary]) is summary
    return summary


def next_cycle(root):
    # Rebuild from immutable results so a restart never loses a qualified parent.
    past = []
    for path in sorted(root.glob("[0-9]*/plan.json")):
        result = path.with_name("result.json")
        if not result.exists():
            return path.parent
        past.append(read(result))
    number = past[-1]["number"] + 1 if past else 1
    folder = root / f"{number:06d}"
    folder.mkdir(exist_ok=True)
    atomic_json(folder / "plan.json", plan(number, past))
    return folder


def review():
    from .report import render

    results = [read(p) for p in sorted(ROOT.glob("[0-9]*/result.json"))[-12:]]
    atomic_json(ROOT / "review.json", {"version": VERSION, "recent": results})
    render(output=ROOT / "index.html")


def publish_review():
    """Publish only a bounded summary, never full logs, host data or weights."""
    from fighter.league.publish import ORIGIN, git, verify_remote

    from .publish import BRANCH, REPORTS

    verify_remote()

    def repo(*args):
        return git(*args, cwd=REPORTS)

    if (
        repo("remote", "get-url", "--push", "origin") != ORIGIN
        or repo("branch", "--show-current") != BRANCH
    ):
        raise RuntimeError("Unexpected results destination")
    name = "skill_review.json"
    payload = read(ROOT / "review.json")
    rows = []
    for r in payload["recent"]:
        summary = {
            k: r[k] for k in ("number", "completed", "skill", "decision", "accepted")
        }
        if "rows" in r:
            summary["failed_commands"] = r["failed_commands"]
            for key, metric in zip(
                ("current", "candidate"), r["rows"][-2:], strict=True
            ):
                summary[key] = {
                    k: metric[k]
                    for k in (
                        "n",
                        "hits",
                        "received",
                        "forward_ns",
                        "received_ns",
                        "flags",
                        "passed",
                    )
                }
            summary["gain_ns"] = r["changes"][-1]
        if "match_score" in r:
            summary["match_score"] = r["match_score"]
            summary["parent_eligible"] = r.get("parent_eligible", parent_for([r]) is r)
        rows.append(summary)
    if not rows or stopped():
        return
    atomic_json(REPORTS / name, {"version": VERSION, "recent": rows})
    repo("add", "--", name)
    if repo("diff", "--cached", "--name-only", "--", name):
        repo(
            "-c",
            "user.name=katari16",
            "-c",
            "user.email=129002230+katari16@users.noreply.github.com",
            "commit",
            "-m",
            f"Record G1 skill trials through cycle {rows[-1]['number']}",
            "--",
            name,
        )
    repo("push", "origin", "HEAD:refs/heads/" + BRANCH)
    atomic_json(
        ROOT / "published.json",
        {
            "utc": time.time(),
            "cycle": rows[-1]["number"],
            "commit": repo("rev-parse", "HEAD"),
        },
    )


def once(lock):
    if stopped():
        emit("paused")
        return
    folder = next_cycle(ROOT)
    n = int(folder.name)
    try:
        summary = cycle(folder, lock)
    except InterruptedError as exc:
        emit(str(exc), cycle=n)
        return
    except Exception as exc:
        # Keep a broken trial for inspection, but do not spin forever on it.
        error = folder / "error.json"
        count = (read(error)["count"] if error.exists() else 0) + 1
        atomic_json(
            error,
            {"count": count, "type": type(exc).__name__, "detail": str(exc)[:250]},
        )
        emit("worker error", cycle=n, count=count)
        if count < 3:
            raise
        summary = {
            **read(folder / "plan.json"),
            "accepted": False,
            "decision": "worker error",
        }
    atomic_json(folder / "result.json", {**summary, "completed": time.time()})
    emit("completed", cycle=n, skill=summary["skill"], decision=summary["decision"])
    review()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--review", action="store_true", help="Rebuild the local diary only"
    )
    parser.add_argument(
        "--publish-review",
        action="store_true",
        help="Update the personal results summary at most hourly",
    )
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Skill worker already active")
            return
        if args.review:
            review()
        else:
            once(lock)
        published = ROOT / "published.json"
        if (
            (args.publish_review or (ROOT / "PUBLISH_REVIEW").is_file())
            and not stopped()
            and (ROOT / "review.json").exists()
            and (not published.exists() or time.time() - read(published)["utc"] >= 3600)
        ):
            publish_review()


if __name__ == "__main__":
    main()
