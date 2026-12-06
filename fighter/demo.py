"""Live GigaBrain skill buttons with an mjswan browser renderer."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time
import webbrowser

from fighter.world import World

ROOT = Path(__file__).resolve().parents[1]


def build(world, output):
    output.mkdir(parents=True, exist_ok=True)
    # Keep the two MuJoCo Python environments separate. Only mjswan's browser
    # build is reused; all physical integration and ONNX inference stay here.
    engine = ROOT / "external/mjswan/src/mjswan/template/dist"
    if not (engine / "mjswan.js").exists():
        python = ROOT / "simulation/.venv/bin/python"
        if not python.exists():
            raise RuntimeError(
                "Run uv sync --project simulation --locked to install the viewer builder"
            )
        subprocess.run([str(python), str(ROOT / "fighter/build_viewer.py")], check=True)
    shutil.copytree(engine, output / "engine", dirs_exist_ok=True)
    # Import the standalone archive utility without importing mjswan's runtime.
    source = ROOT / "external/mjswan/src/mjswan/build/mjz.py"
    module_spec = importlib.util.spec_from_file_location("mjswan_archive", source)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    module.to_zip_deflated(world.spec, str(output / "scene.mjz"))
    for path in (ROOT / "fighter/web").iterdir():
        shutil.copyfile(path, output / path.name)


class LiveSimulation:
    def __init__(self, world, policy_path=None):
        self.world = world
        self.selector = None
        self.policy_name = None
        if policy_path:
            import torch
            from fighter.checkpoint import load, verify
            from fighter.env import SkillFightEnv

            torch.set_num_threads(2)
            self.observer = SkillFightEnv(world=world)
            run = verify(policy_path, self.observer.names)
            if run.get("robot_model", "benchmark") != world.robot_model:
                raise ValueError(
                    "Policy robot variant differs; choose --robot or train for this model"
                )
            self.selector = load(policy_path, self.observer.names)
            self.policy_name = Path(policy_path).name
        self.lock = threading.Lock()
        self.paused = False
        self.error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.is_set():
            start = time.monotonic()
            with self.lock:
                if not self.paused and self.error is None:
                    try:
                        if self.selector is not None and self.world.steps % 10 == 0:
                            self.observer.decisions = self.world.steps // 10
                            action, _ = self.selector.predict(
                                self.observer.observe(1),
                                action_masks=self.observer.masks_for(1),
                                deterministic=True,
                            )
                            self.world.command(1, self.observer.names[int(action)])
                        self.world.step()
                    except Exception as exc:
                        self.error = str(exc)
                        self.paused = True
            self.stop.wait(max(0, 0.02 - (time.monotonic() - start)))

    def state(self):
        with self.lock:
            return dict(
                qpos=self.world.data.qpos.tolist(),
                time=self.world.steps * 0.02,
                skills=list(self.world.clips),
                active=[c.skill for c in self.world.controllers],
                ready=[self.world.ready(i) for i in range(2)],
                score=self.world.score.tolist(),
                paused=self.paused,
                error=self.error,
                policy=[None, self.policy_name],
            )

    def command(self, message):
        with self.lock:
            kind = message.get("type")
            if kind == "skill":
                player, skill = message.get("player"), message.get("skill")
                if player == 1 and self.selector is not None:
                    raise ValueError("Robot 2 is controlled by the policy")
                if player not in (0, 1) or skill not in self.world.clips:
                    raise ValueError("Invalid player or skill")
                accepted = self.world.command(player, skill)
            elif kind == "pause":
                self.paused = not self.paused
                accepted = True
            elif kind == "reset":
                separation = float(message.get("separation", 2.1))
                self.world.reset(separation)
                self.error = None
                accepted = True
            else:
                raise ValueError("Unknown command")
            return {"accepted": accepted}


def serve(world, output, port, browser=True, policy_path=None):
    live = LiveSimulation(world, policy_path)

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def json(self, value, status=200):
            body = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/state":
                self.json(live.state())
            else:
                super().do_GET()

        def do_POST(self):
            # Local viewer only. Reject cross-origin browser commands.
            origin = self.headers.get("Origin")
            if self.path != "/command" or origin not in (
                None,
                f"http://127.0.0.1:{port}",
                f"http://localhost:{port}",
            ):
                self.json({"error": "Invalid command origin or endpoint"}, 403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length < 4096:
                    raise ValueError("Invalid command size")
                message = json.loads(self.rfile.read(length))
                if not isinstance(message, dict):
                    raise ValueError("Expected an object")
                self.json(live.command(message))
            except (ValueError, TypeError) as exc:
                self.json({"error": str(exc)}, 400)

    server = ThreadingHTTPServer(
        ("127.0.0.1", port), partial(Handler, directory=str(output))
    )
    live.thread.start()
    url = f"http://127.0.0.1:{port}"
    print(f"Live GigaBrain arena: {url}", flush=True)
    if browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    finally:
        live.stop.set()
        live.thread.join()
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "fighter/output/web")
    parser.add_argument("--port", type=int, default=18767)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument(
        "--policy", type=Path, help="Control robot 2 with a saved skill selector"
    )
    parser.add_argument("--robot", choices=["benchmark", "boxing"], default="boxing")
    args = parser.parse_args()
    world = World(robot_model=args.robot)
    build(world, args.output)
    if not args.build_only:
        serve(world, args.output, args.port, not args.no_browser, args.policy)
