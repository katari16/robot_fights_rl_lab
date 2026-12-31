"""Watch identical G1 policies play both sides of a live MuJoCo bout in mjswan."""

import argparse
import json
import shutil
import threading
import webbrowser
from collections import OrderedDict
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import numpy as np

from fighter.demo import build
from fighter.league import RUNS, footwork, timing
from fighter.league.arena import ROOT, STORE, bout, exported, make_arena

FIRST = 365006
OUTPUT = ROOT / "fighter/output/selfplay-viewer"
WEB = ROOT / "fighter/spectator"


def roster():
    """Only offer local, evaluated exports. Never resolve a browser-provided path."""
    entries = {}
    steps = [2300]
    evaluation = timing.OUT / "evaluation.json"
    if evaluation.is_file():
        best = json.loads(evaluation.read_text())["best_step"]
        if best and best not in steps:
            steps.insert(0, best)
    for step in steps:
        path = timing.OUT / f"step_{step:06}.npz"
        if (
            path.is_file()
            and timing.PARENT.is_file()
            and (STORE / "footwork_push.json").is_file()
        ):
            entries[f"timing-{step}"] = (f"Timing {step}", timing.PARENT, path)
    board = STORE / "board.json"
    if board.is_file():
        for method, name in zip(RUNS, ("PPO", "Double DQN", "Paired"), strict=True):
            row = json.loads(board.read_text())["best"].get(method)
            if not row:
                continue
            step = int(row["player"].split("step_")[-1])
            path = STORE / method / f"step_{step:06}.npz"
            if path.is_file():
                entries[f"{method}-{step}"] = (f"{name} {step}", path, None)
    if not entries:
        raise FileNotFoundError(
            "Install the timing and parent checkpoints or run a league evaluation first"
        )
    return entries


class Frames:
    """Tap the league's control tick recorder without changing the decisions."""

    def __init__(self, emit):
        self.emit = emit
        self.batch = []
        self.ticks = 0

    def append(self, item):
        pose, score, skills = item
        self.batch.append([np.round(pose, 6).tolist(), score.tolist(), skills])
        self.ticks += 1
        if len(self.batch) == 25:
            self.flush()

    def flush(self):
        if self.batch:
            self.emit({"frames": self.batch})
            self.batch = []


def mirror(env, weights, policy, seed, emit):
    # Independent state machines. Each sees the same simulation instant from its
    # own pelvis before either player can change the world at this decision.
    red = timing.Approach(policy) if policy is not None else None
    blue = timing.Approach(policy) if policy is not None else None
    recorder = Frames(emit)
    env.recording = recorder
    try:
        _, record = bout(
            env, weights, "self", weights, seed, 0, decide=red, opponent_decide=blue
        )
        recorder.flush()
        if recorder.ticks != record["ticks"]:
            raise ValueError("Missing simulator frames")
        return {
            "ticks": record["ticks"],
            "score": [record["points"], record["against"]],
            "outcome": record["outcome"],
            "separation": record["separation"],
            "events": [
                {
                    "tick": round(e["time"] * 50),
                    "side": e["player"],
                    "skill": e["skill"],
                }
                for e in env.world.events
            ],
        }
    finally:
        env.recording = None


class Matches:
    def __init__(self):
        self.lock = threading.Lock()
        self.entries = roster()
        self.cache = OrderedDict()
        self.worlds = {}

    def menu(self):
        # Keep previous options available to clients with an open tab.
        current = roster()
        self.entries.update(current)
        return {key: value[0] for key, value in current.items()}

    def arena(self, steps):
        if steps not in self.worlds:
            if steps:
                footwork.qualified()
                env = footwork.arena()
                env.two_sided = True
            else:
                env = make_arena()
            self.worlds[steps] = env
        return self.worlds[steps]

    def stream(self, key, seed, send):
        with self.lock:
            identity = (key, seed)
            if identity in self.cache:
                self.cache.move_to_end(identity)
                for line in self.cache[identity]:
                    send(line)
                return
            name, parent, path = self.entries[key]
            env = self.arena(path is not None)
            policy = (
                timing.load_policy(path, timing.signature(parent)) if path else None
            )
            chunks = []

            def emit(row):
                line = (
                    json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                ).encode()
                chunks.append(line)
                send(line)

            emit({"agent": name, "seed": seed, "hz": 50, "duration": 30})
            result = mirror(env, exported(parent), policy, seed, emit)
            emit({"result": result})
            self.cache[identity] = chunks
            if len(self.cache) > 8:
                self.cache.popitem(last=False)
            print(name, seed, result["score"], flush=True)


def serve(port, output, browser):
    matches = Matches()
    env = matches.arena(any(row[2] for row in matches.entries.values()))
    env.world.reset(0.65)
    build(env.world, output, WEB, hide_front=True)
    shutil.copyfile(ROOT / "simulation/assets/rsl-mark.svg", output / "mark.svg")

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/agents":
                body = json.dumps(matches.menu()).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif url.path == "/match":
                args = parse_qs(url.query)
                agent = args.get("agent", [""])[0]
                try:
                    seed = int(args.get("seed", [""])[0])
                    if agent not in matches.entries or not 1 <= seed <= 2_000_000_000:
                        raise ValueError()
                except ValueError:
                    self.send_error(400, "Invalid agent or start")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                try:
                    matches.stream(agent, seed, self.wfile.write)
                except (BrokenPipeError, ConnectionResetError):
                    return
                except (ValueError, RuntimeError, ArithmeticError, OSError) as exc:
                    print("Simulation failed", repr(exc), flush=True)
                    self.wfile.write(
                        b'{"error":"Simulation failed. Check the viewer log."}\n'
                    )
            else:
                super().do_GET()

    with ThreadingHTTPServer(
        ("127.0.0.1", port), partial(Handler, directory=str(output))
    ) as server:
        default = (
            "timing-2300"
            if "timing-2300" in matches.entries
            else next(iter(matches.entries))
        )
        threading.Thread(
            target=matches.stream, args=(default, FIRST, lambda _: None), daemon=True
        ).start()
        url = f"http://127.0.0.1:{port}"
        print(f"G1 self play at {url}", flush=True)
        if browser:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18773)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    serve(args.port, OUTPUT, not args.no_browser)
