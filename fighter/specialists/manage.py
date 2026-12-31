"""Supervise local GPU training and paired CPU tests under a fixed deadline."""

import argparse
import fcntl
import hashlib
import json
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path

from fighter.league.manage import CRON, DIGEST, PYTHON, session
from fighter.specialists import ROOT, SKILLS, STORE, UPSTREAM, run_name
from fighter.specialists.train import atomic_json

TRAIN = UPSTREAM / ".venv/bin/python"
MODULE = "fighter.specialists."
WINDOW = 72 * 3600
SELECTORS = {
    "selector": [],
    "tempo_selector": ["--tempo"],
    "impact_selector": ["--impact"],
    "mirror_selector": ["--mirror", "--workers", "4"],
}


def experiments():
    for skill in SKILLS:
        yield skill, skill, [], []
    if (STORE / "stances.npy").exists() and (STORE / "entry.enabled").is_file():
        yield (
            run_name(SKILLS[0], True),
            SKILLS[0],
            ["--entry", "--eager", "--interval", "250"],
            ["--entry"],
        )
    if (STORE / "impact.enabled").is_file():
        for skill in SKILLS:
            yield (
                run_name(skill, impact=True),
                skill,
                ["--impact", "--tempo", "1.0", "--interval", "500"],
                ["--impact"],
            )
            if (STORE / "assisted.enabled").is_file():
                yield "assisted_" + skill, skill, None, ["--assisted"]


def training_run(name, skill):
    return STORE / (
        run_name(skill, impact=True) if name.startswith("assisted_") else name
    )


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def paused():
    return (STORE / "STOP").exists() or (STORE.parent / "state_league/STOP").exists()


def launch(name, cmd):
    if session("sm-" + name) or paused():
        return
    log = STORE / (name + ".log")
    command = (
        "exec " + shlex.join(map(str, cmd)) + " >> " + shlex.quote(str(log)) + " 2>&1"
    )
    subprocess.run(
        ["tmux", "new-session", "-d", "-s", "g1-sm-" + name, "-c", str(ROOT), command],
        check=True,
    )
    print("Started", name, flush=True)


def environment():
    return [
        "env",
        "OMP_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
        "OPENBLAS_NUM_THREADS=1",
        "PYTHONUNBUFFERED=1",
        "TORCHINDUCTOR_COMPILE_THREADS=5",
        f"MPLCONFIGDIR={STORE}/mpl",
    ]


def recover(skill, now, motion, train_args):
    """Stop only a verified, silent local trainer after a long compile allowance."""
    log = STORE / (skill + ".log")
    if not log.exists() or now - log.stat().st_mtime < 2700:
        return
    try:
        pid = int(
            subprocess.check_output(
                ["tmux", "list-panes", "-t", "=g1-sm-" + skill, "-F", "#{pane_pid}"],
                text=True,
            ).strip()
        )
        proc = Path("/proc") / str(pid)
        cmd = (proc / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
        age = int(
            subprocess.check_output(["ps", "-o", "etimes=", "-p", str(pid)], text=True)
        )
        if (
            cmd[1:-2] == ["-m", MODULE + "train", motion, *train_args]
            and cmd[-2] == "--hours"
            and age >= 2700
            and (proc / "cwd").resolve() == ROOT
            and (proc / "exe").resolve() == TRAIN.resolve()
            and os.getpgid(pid) == pid
            and not paused()
        ):
            print("Stalled trainer", skill, pid, flush=True)
            os.killpg(pid, signal.SIGTERM)
    except (
        ValueError,
        FileNotFoundError,
        ProcessLookupError,
        subprocess.CalledProcessError,
    ):
        return


def check():
    now = int(time.time())
    until = read(STORE / "window.json")["until"]
    if paused():
        return
    (STORE / "heartbeat").touch()
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), flush=True)
    state = read(STORE / "attempts.json")
    for skill, motion, train_args, eval_args in experiments():
        run = STORE / skill
        source = training_run(skill, motion)
        progress = read(source / "progress.json")
        step = progress.get("iteration", 0)
        attempts = state.setdefault(skill, {})
        if attempts.get("step") != step:
            attempts.update(step=step, starts=0, tests=0)
        seconds = until - now
        # A world loads several GB of assets. Serialize comparisons of the
        # same movement, including its assisted and unassisted transfers.
        evaluation = [
            "timeout",
            "25m",
            "flock",
            STORE / (motion + ".eval.lock"),
            *environment(),
            PYTHON,
            "-m",
            MODULE + "evaluate",
            motion,
            *eval_args,
        ]
        if train_args is not None and session("sm-" + skill):
            recover(skill, now, motion, train_args)
        elif (
            train_args is not None
            and not progress.get("complete")
            and seconds > 600
            and attempts["starts"] < 3
            and not (run / "retired").exists()
        ):
            launch(
                skill,
                [
                    *environment(),
                    TRAIN,
                    "-m",
                    MODULE + "train",
                    motion,
                    *train_args,
                    "--hours",
                    min(22, (seconds - 300) / 3600),
                ],
            )
            attempts["starts"] += 1
        latest = read(run / "latest.json")
        if (
            step > latest.get("iteration", 0)
            and attempts["tests"] < 3
            and (source / "actor.npz").exists()
            and not session("sm-test-" + skill)
        ):
            launch(
                "test-" + skill,
                evaluation,
            )
            attempts["tests"] += 1
        print(skill, step, attempts, "tested", latest.get("iteration"), flush=True)
        if (
            (seconds <= 0 or progress.get("complete"))
            and not session("sm-" + source.name)
            and step == latest.get("iteration")
            and (run / "best.json").exists()
            and not (run / "final.json").exists()
            and not (run / "final.started").exists()
            and not session("sm-test-" + skill)
        ):
            launch(
                "final-" + skill,
                [*evaluation, "--final"],
            )
            (run / "final.started").touch()
    for label, args in SELECTORS.items():
        if not (STORE / (label + ".enabled")).exists() or until - now <= 900:
            continue
        from fighter.specialists.selector import (
            candidates,
            impact_manifest,
            mirror_manifest,
            tempo_manifest,
        )

        ready = {
            "selector": candidates,
            "tempo_selector": tempo_manifest,
            "impact_selector": impact_manifest,
            "mirror_selector": mirror_manifest,
        }[label]
        selector = STORE / label
        progress = read(selector / "status.json")
        attempts = state.setdefault(label, {})
        step = progress.get("step", 0)
        if attempts.get("step") != step:
            attempts.update(step=step, starts=0)
        if (
            not session("sm-" + label)
            and not progress.get("complete")
            and attempts["starts"] < 3
            and ((selector / "manifest.json").exists() or ready())
        ):
            launch(
                label,
                [
                    *environment(),
                    PYTHON,
                    "-m",
                    MODULE + "selector",
                    *args,
                ],
            )
            attempts["starts"] += 1
    atomic_json(STORE / "attempts.json", state)
    if (STORE / "publish.enabled").exists():
        published = STORE / "published"
        last = published.stat().st_mtime if published.exists() else 0
        if now - last >= (300 if until <= now else 3600):
            launch(
                "publish",
                ["timeout", "6m", *environment(), PYTHON, "-m", MODULE + "publish"],
            )


def start():
    if paused():
        raise SystemExit("Paused by a STOP file")
    if not TRAIN.is_file() or not PYTHON.is_file():
        raise SystemExit("Sync both Python environments first")
    if not CRON.is_file() or hashlib.sha256(CRON.read_bytes()).hexdigest() != DIGEST:
        raise SystemExit("Install the pinned Supercronic binary first")
    window = STORE / "window.json"
    now = int(time.time())
    if not window.exists():
        atomic_json(window, {"start": now, "until": now + WINDOW})
    remaining = read(window)["until"] - now
    if remaining <= 0:
        raise SystemExit("Experiment window closed")
    tab = STORE / "crontab"
    command = shlex.join([str(PYTHON), "-m", MODULE + "manage", "check"])
    tab.write_text(
        "*/3 * * * * cd "
        + shlex.quote(str(ROOT))
        + " && "
        + command
        + " >> "
        + shlex.quote(str(STORE / "checks.log"))
        + " 2>&1\n"
    )
    subprocess.run([CRON, "-test", tab], check=True)
    # Leave time for one final CPU assessment. Never extend the training window on restart.
    launch("cron", ["timeout", str(remaining + 1800), CRON, "-no-reap", "-quiet", tab])
    check()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["start", "check", "status"])
    args = parser.parse_args()
    STORE.mkdir(exist_ok=True, parents=True)
    with (STORE / "manage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.command == "status":
            print(
                "Paused",
                paused(),
                "cron",
                session("sm-cron"),
                read(STORE / "window.json"),
            )
            for k, motion, *_ in experiments():
                source = training_run(k, motion)
                print(
                    k,
                    "running",
                    session("sm-" + source.name),
                    read(source / "progress.json"),
                )
                print("latest", read(STORE / k / "latest.json").get("summary"))
            for label in SELECTORS:
                print(label, read(STORE / label / "status.json") or "waiting")
        elif args.command == "start":
            start()
        else:
            check()


if __name__ == "__main__":
    main()
