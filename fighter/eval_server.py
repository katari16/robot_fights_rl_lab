"""Local mjswan checkpoint evaluation. Run from the repository root on Linux."""

import argparse
import hashlib
import json
import logging
import os
import queue
import re
import shutil
import threading
import uuid
import webbrowser
from datetime import UTC, datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from fighter.demo import build
from fighter.skill_eval import PROTOCOL, cases, evaluate, make_world
from fighter.trackers import MAX_BYTES, MODEL_DIR, export_gigabrain, schema
from fighter.worker import Worker

HERE = Path(__file__).resolve().parent
USER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,31}")
ID = re.compile(r"[a-f0-9]{32}")
LIMIT = 8


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
    tmp.replace(path)


class Experiments:
    worker = Worker
    protocol = PROTOCOL
    contract = staticmethod(schema)

    def __init__(self, root, world):
        self.root = root
        self.world = world
        self.jobs = queue.Queue(LIMIT)
        self.lock = threading.Lock()
        self.status = {}
        self.models = {}
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        for path in self.root.glob("*/model.json"):
            model = json.loads(path.read_text())
            self.models[model["id"]] = model
        for path in self.root.glob("*/summary.json"):
            record = json.loads(path.read_text())
            self.status[record["id"]] = record
        self.thread = threading.Thread(target=self.process, daemon=True)
        self.thread.start()

    def upload(self, user, name, raw):
        if not USER.fullmatch(user):
            raise ValueError(
                "Use 1 to 32 letters, numbers, dots, underscores or hyphens. Start with a letter or number."
            )
        if not re.fullmatch(r"[^/\\\x00-\x1f]{1,120}\.onnx", name, re.IGNORECASE):
            raise ValueError("Choose a single .onnx checkpoint")
        digest = hashlib.sha256(raw).hexdigest()
        with self.lock:
            for m in self.models.values():
                if m["username"] == user and m["sha256"] == digest:
                    return m
        with self.worker(raw):
            pass
        model = {
            "id": uuid.uuid4().hex,
            "username": user,
            "name": name,
            "sha256": digest,
            "size": len(raw),
        }
        folder = self.root / model["id"]
        folder.mkdir(mode=0o700)
        (folder / "model.onnx").write_bytes(raw)
        save(folder / "model.json", model)
        with self.lock:
            self.models[model["id"]] = model
        return model

    def info(self, site):
        return {
            "backend": self.world.backend,
            "protocol": self.protocol,
            "history": self.history(),
            "baseline": (site / "gigabrain.onnx").exists(),
        }

    def plan(self, message):
        schedule = cases(
            message.get("skill"),
            message.get("force"),
            message.get("direction"),
            message.get("phase"),
            message.get("repeats", 1),
        )
        return schedule, {"skill": message["skill"], "count": len(schedule)}

    def evaluate_job(self, raw, schedule, progress):
        result = evaluate(self.world, raw, schedule, progress)
        return result, {
            "clean": result["clean_passes"],
            "pushed": result["pushed_passes"],
        }

    def submit(self, message):
        if not isinstance(message, dict):
            raise TypeError("Expected trial settings")
        key = message.get("model")
        if not isinstance(key, str) or not ID.fullmatch(key):
            raise ValueError("Upload a checkpoint first")
        schedule, fields = self.plan(message)
        with self.lock:
            if key not in self.models:
                raise ValueError("Checkpoint unavailable. Upload it again.")
            m = self.models[key]
            record = {
                "id": uuid.uuid4().hex,
                "model": key,
                "name": m["name"],
                "username": m["username"],
                "sha256": m["sha256"],
                "created": datetime.now(UTC).isoformat(),
                "backend": self.world.backend,
                "protocol": self.protocol,
                **fields,
                "status": "queued",
                "progress": 0,
            }
            self.jobs.put_nowait((record["id"], schedule))
            self.status[record["id"]] = record
            return dict(record)

    def update(self, key, **changes):
        with self.lock:
            self.status[key].update(changes)
            return self.status[key].copy()

    def process(self):
        while True:
            key, schedule = self.jobs.get()
            record = self.update(key, status="running")
            try:
                raw = (self.root / record["model"] / "model.onnx").read_bytes()
                if hashlib.sha256(raw).hexdigest() != record["sha256"]:
                    raise ValueError(
                        "The stored file differs from the submitted checkpoint"
                    )

                def progress(i, skill, fraction, key=key):
                    self.update(
                        key, current=skill, index=i + 1, progress=round(fraction, 3)
                    )

                result, fields = self.evaluate_job(raw, schedule, progress)
                folder = self.root / key
                folder.mkdir(mode=0o700)
                summary = dict(
                    record,
                    status="done",
                    progress=1,
                    **fields,
                )
                result["submission"] = summary
                save(folder / "result.json", result)
                save(folder / "summary.json", summary)
                self.update(key, **summary)
            except Exception as exc:
                logging.getLogger(__name__).exception("Evaluation failed")
                self.update(key, status="error", error=str(exc)[:240])
            finally:
                self.jobs.task_done()

    def history(self):
        with self.lock:
            complete = [s.copy() for s in self.status.values() if s["status"] == "done"]
        return sorted(complete, key=lambda s: s["created"], reverse=True)[:50]


def serve(app, site, port, browser=True):
    # A model is validated in its own subprocess before it can enter the queue.
    upload_gate = threading.BoundedSemaphore(1)

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def end_headers(self):
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def respond(self, value, code=200):
            body = json.dumps(value, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def allowed(self):
            hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
            return self.headers.get("Host") in hosts and self.headers.get("Origin") in (
                None,
                *("http://" + host for host in hosts),
            )

        def do_GET(self):
            if not self.allowed():
                return self.respond({"error": "Use the local evaluator URL"}, 403)
            path = urlsplit(self.path).path
            if path == "/api/info":
                return self.respond(app.info(site))
            if path == "/api/contract":
                return self.respond(app.contract())
            match = re.fullmatch(r"/api/(status|result)/([a-f0-9]{32})", path)
            if match:
                kind, key = match.groups()
                with app.lock:
                    record = app.status.get(key, {}).copy()
                if record and kind == "status":
                    return self.respond(record)
                if record.get("status") == "done" and kind == "result":
                    body = (app.root / key / "result.json").read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    return self.wfile.write(body)
                return self.respond({"error": "Run unavailable"}, 404)
            return super().do_GET()

        def do_POST(self):
            if not self.allowed() or self.headers.get("X-RSL-Eval") != "1":
                return self.respond({"error": "Use the local evaluator page"}, 403)
            try:
                self.connection.settimeout(45)
                length = int(self.headers.get("Content-Length", "0"))
                if self.path == "/api/upload":
                    if not 0 < length <= MAX_BYTES:
                        raise ValueError("Upload one ONNX file up to 64 MiB")
                    if not upload_gate.acquire(blocking=False):
                        return self.respond(
                            {
                                "error": "Another upload is validating. Try again shortly."
                            },
                            429,
                        )
                    try:
                        raw = self.rfile.read(length)
                        if len(raw) != length:
                            raise ValueError("Incomplete checkpoint")
                        m = app.upload(
                            self.headers.get("X-Username", ""),
                            self.headers.get("X-Filename", ""),
                            raw,
                        )
                        return self.respond(m, 201)
                    finally:
                        upload_gate.release()
                if self.path == "/api/run" and 0 < length <= 2048:
                    return self.respond(
                        app.submit(json.loads(self.rfile.read(length))), 202
                    )
                raise ValueError("Invalid request")
            except queue.Full:
                self.respond(
                    {"error": "The evaluation queue is full. Try again shortly."}, 429
                )
            except (TypeError, ValueError, TimeoutError) as exc:
                self.respond({"error": str(exc)[:250]}, 400)

    with ThreadingHTTPServer(
        ("127.0.0.1", port), partial(Handler, directory=str(site))
    ) as server:
        url = f"http://127.0.0.1:{port}/"
        print(f"Controller evaluation at {url}", flush=True)
        if browser:
            webbrowser.open(url)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "output/eval")
    parser.add_argument("--port", type=int, default=18770)
    parser.add_argument("--backend", choices=("mjlab", "mujoco"), default="mjlab")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a port from 1 to 65535")
    os.umask(0o077)
    site = args.root / "public"
    w = make_world(args.backend, args.device)
    w.reset(separation=1.65, yaw=-1.5707963267948966, parallel=True, motor_delay=2)
    build(w, site, HERE / "eval_ui", hide_front=True)
    shutil.copyfile(HERE.parent / "simulation/assets/rsl-mark.svg", site / "rsl.svg")
    shutil.copyfile(HERE / "checkpoints/eval/student.onnx", site / "student.onnx")
    save(site / "contract.json", schema())
    if (MODEL_DIR / "policy_encoder.onnx").exists() and (
        MODEL_DIR / "policy_decoder.onnx"
    ).exists():
        export_gigabrain(site / "gigabrain.onnx")
        shutil.copyfile(MODEL_DIR / "LICENSE", site / "GigaBrain-LICENSE.txt")
    app = Experiments(args.root / "private", w)
    serve(app, site, args.port, not args.no_browser)


if __name__ == "__main__":
    main()
