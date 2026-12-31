"""Per-user cron for the bounded G1 runs. All paths are relative to this checkout."""

import argparse
import fcntl
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from fighter.league import RUNS, finished, review, training_complete

ROOT = Path(__file__).resolve().parents[2]
RUNTIME_STORE = ROOT / "fighter/output/state_league"
STORE = RUNTIME_STORE
PYTHON = ROOT / "fighter/.venv/bin/python"
CRON = STORE / "supercronic"
DIGEST = "e618162b8c48b42027460defcfebf68349011c99c65e263a9965623a035be48f"
TRAINERS = RUNS
AUXILIARY = ("timing", "followup", "balance")


def recover_stalled(method, now):
    """Only stop a verified trainer process group after its own rollout timeout."""
    # Trainers write to a fixed checkout path. A test or an offline assessment
    # of another store cannot determine whether these live sessions are stale.
    if STORE != RUNTIME_STORE or method not in (*TRAINERS, *AUXILIARY):
        return
    pane = subprocess.run(
        [
            "tmux",
            "list-panes",
            "-t",
            "=g1-" + method,
            "-F",
            "#{pane_pid} #{pane_start_command}",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    if pane.returncode or len(pane.stdout.splitlines()) != 1:
        return
    pid = int(pane.stdout.split()[0])
    proc = Path("/proc") / str(pid)
    try:
        cmd = (proc / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
        expected = (
            ["-m", "fighter.league." + method]
            if method in AUXILIARY
            else ["-m", "fighter.league.train", method]
        )
        if (
            cmd[1:] != expected
            or (proc / "cwd").resolve() != ROOT
            or (proc / "exe").resolve() != PYTHON.resolve()
            or os.getpgid(pid) != pid
        ):
            return
        # A relaunch can have an old status file until it finishes a full batch.
        started = float(
            subprocess.check_output(
                ["ps", "-o", "etimes=", "-p", str(pid)], text=True
            ).strip()
        )
        status = STORE / method / "status.json"
        if started < 1500 or (status.exists() and now - status.stat().st_mtime < 1500):
            return
        if (STORE / "STOP").exists():
            return
        print("Restarting unresponsive trainer", method, pid, flush=True)
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, FileNotFoundError, subprocess.CalledProcessError):
        return


def session(name):
    return (
        subprocess.run(
            ["tmux", "has-session", "-t", "=g1-" + name],
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )


def spawn(name, cmd):
    if session(name):
        return
    command = (
        "exec "
        + shlex.join(map(str, cmd))
        + " >> "
        + shlex.quote(str(STORE / (name + ".log")))
        + " 2>&1"
    )
    subprocess.run(
        ["tmux", "new-session", "-d", "-s", "g1-" + name, "-c", str(ROOT), command],
        check=True,
    )
    print("Launched", name, flush=True)


def complete():
    required = ["final.json", "mjlab_final.json"]
    if (STORE / "balance.enabled").is_file():
        required.append("balance/final.json")
    return training_complete(STORE) and all((STORE / f).is_file() for f in required)


def check():
    if (STORE / "STOP").exists():
        return
    now = time.time()
    (STORE / "heartbeat").touch()
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), flush=True)
    if complete():
        if (STORE / "publish.enabled").exists() and not (
            STORE / "published.final"
        ).exists():
            publish()
        return
    prefix = [
        "env",
        "OMP_NUM_THREADS=1",
        "OPENBLAS_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
        "PYTHONUNBUFFERED=1",
        "MPLCONFIGDIR=" + str(STORE / "matplotlib"),
        PYTHON,
        "-m",
    ]
    for m in TRAINERS:
        if finished(STORE, m):
            continue
        status = STORE / m / "status.json"
        if status.exists():
            row = json.loads(status.read_text())
            print(
                m,
                row["step"],
                row["bouts"],
                row["active_seconds"],
                "seconds",
                flush=True,
            )
        if session(m):
            if not status.exists() or now - status.stat().st_mtime > 1500:
                recover_stalled(m, now)
            continue
        spawn(m, [*prefix, "fighter.league.train", m])
    if not all(any((STORE / m).glob("step_*.npz")) for m in TRAINERS):
        return
    final = training_complete(STORE)
    if not final and (STORE / "board.json").exists():
        board = json.loads((STORE / "board.json").read_text())
        archive = STORE / "counters.json"
        last_search = json.loads(archive.read_text()) if archive.exists() else {}
        if (
            board["leader"] != "reference"
            and now - last_search.get("finished", 0) >= 1800
        ):
            spawn("search", [*prefix, "fighter.league.search"])
    if final:
        run_cpu = not (STORE / "final.json").exists()
        run_gpu = (STORE / "selection.json").exists() and not (
            STORE / "mjlab_final.json"
        ).exists()
    else:
        run_cpu = any(
            not (
                STORE
                / "dev"
                / (m + "_" + max((STORE / m).glob("step_*.npz")).stem + ".json")
            ).exists()
            for m in TRAINERS
        )
        board = STORE / "board.json"
        cross = STORE / "crossplay.json"
        run_cpu = (
            run_cpu
            or not cross.exists()
            or (board.exists() and cross.stat().st_mtime < board.stat().st_mtime)
        )
        run_cpu = (
            run_cpu
            or not board.exists()
            or any(
                p.stat().st_mtime > board.stat().st_mtime
                for p in (STORE / "dev").glob("*.json")
            )
        )
        last = STORE / "mjlab.json"
        run_gpu = not last.exists() or now - last.stat().st_mtime >= 4 * 3600
    if run_cpu:
        spawn("dev", [*prefix, "fighter.league.benchmark"])
    if run_gpu:
        spawn("mjlab", [*prefix, "fighter.league.benchmark", "--gpu"])
    for method in AUXILIARY:
        if (
            not (STORE / (method + ".enabled")).is_file()
            or (STORE / "STOP").exists()
            or (
                final
                and (method != "balance" or (STORE / "balance/final.json").is_file())
            )
        ):
            continue
        status = STORE / method / "status.json"
        if not session(method):
            spawn(method, [*prefix, "fighter.league." + method])
        elif not status.exists() or now - status.stat().st_mtime > 1500:
            recover_stalled(method, now)
    if not final:
        review.record(STORE, now)


def publish():
    if (STORE / "STOP").exists() or (STORE / "published.final").exists():
        return
    from fighter.league.publish import publish_results

    done = complete()
    publish_results()
    if done:
        (STORE / "published.final").touch()


def start(enable_publication):
    if (STORE / "STOP").exists():
        raise SystemExit(f"Paused by {STORE / 'STOP'}")
    if enable_publication:
        from fighter.league.publish import verify_remote

        verify_remote()
        (STORE / "publish.enabled").touch()
    if complete():
        check()
        return
    if not shutil.which("tmux") or not PYTHON.is_file():
        raise SystemExit("Install tmux and sync the fighter environment first")
    if not CRON.is_file() or hashlib.sha256(CRON.read_bytes()).hexdigest() != DIGEST:
        raise SystemExit("Expected the pinned linux-amd64 Supercronic v0.2.52 binary")
    tab = STORE / "crontab"
    cmd = (
        "cd "
        + shlex.quote(str(ROOT))
        + " && "
        + shlex.join([sys.executable, "-m", "fighter.league.manage"])
    )
    log = " >> " + shlex.quote(str(STORE / "checks.log")) + " 2>&1"
    tab.write_text(
        "*/3 * * * * "
        + cmd
        + " check"
        + log
        + "\n7 * * * * "
        + cmd
        + " publish-if-enabled"
        + log
        + "\n"
    )
    subprocess.run([CRON, "-test", tab], check=True)
    # Finite outer lifetime even if a persistent dependency fails. Starting
    # again resumes the active-hours counters, never extends a completed run.
    spawn("cron", ["timeout", "72h", CRON, "-no-reap", "-quiet", tab])
    check()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["start", "check", "status", "publish-if-enabled"]
    )
    parser.add_argument(
        "--publish", action="store_true", help="Opt in to the personal results branch"
    )
    args = parser.parse_args()
    STORE.mkdir(parents=True, exist_ok=True)
    lock = (STORE / "manage.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    if args.command == "start":
        start(args.publish)
    elif args.command == "check":
        check()
    elif args.command == "publish-if-enabled":
        if (STORE / "publish.enabled").exists():
            publish()
    else:
        print(
            "Paused"
            if (STORE / "STOP").exists()
            else "Finished"
            if complete()
            else "In progress"
        )
        for name in ("cron", *TRAINERS, "dev", "mjlab", "search", *AUXILIARY):
            print(name, "running" if session(name) else "idle")
        if (STORE / "counters.json").exists():
            counters = json.loads((STORE / "counters.json").read_text())
            print(
                "Opening search",
                counters["rounds"],
                "rounds,",
                len(counters["archive"]),
                "counters retained",
            )
        for name in [
            *(m + "/status" for m in TRAINERS),
            *(m + "/status" for m in AUXILIARY),
            "board",
            "mjlab",
            "final",
            "mjlab_final",
        ]:
            path = STORE / (name + ".json")
            if not path.exists():
                continue
            data = json.loads(path.read_text())
            if "active_seconds" in data:
                unit = "trials" if name == "balance/status" else "bouts"
                print(
                    name,
                    data[unit],
                    unit + ",",
                    round(data["active_seconds"] / 3600, 3),
                    "active hours",
                )
            else:
                print(
                    name,
                    data.get("leader", data.get("selected", "")),
                    {
                        k: round(s["score"], 4)
                        for k, s in data.get("results", data.get("best", {})).items()
                    },
                )


if __name__ == "__main__":
    main()
