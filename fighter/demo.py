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

import numpy as np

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
    # mjswan briefly initializes its scene before pause/setPose. Give it a
    # separated standing keyframe, so that initialization never starts with two
    # interpenetrating robots at the origin. This archive is a renderer input;
    # the authoritative world continues in the Python physics backend.
    view_spec = world.spec.copy()
    for i in range(2):
        root = view_spec.body(f"g1_{i}/pelvis")
        root.pos = world.data.qpos[36 * i : 36 * i + 3]
        root.quat = world.data.qpos[36 * i + 3 : 36 * i + 7]
    view_spec.add_key(
        name="standing",
        qpos=world.data.qpos,
        ctrl=(
            np.zeros(world.model.nu)
            if world.motors
            else np.r_[world.data.qpos[7:36], world.data.qpos[43:72]]
        ),
    )
    module.to_zip_deflated(view_spec, str(output / "scene.mjz"))
    collision_view = view_spec.copy()
    # This archive is a pose renderer. Explicit self/floor pairs may reference
    # hidden checkpoint proxies, so omit them from the display-only copy.
    for pair in list(collision_view.pairs):
        collision_view.delete(pair)
    for body in collision_view.bodies:
        if not body.name.startswith(("g1_0/", "g1_1/")):
            continue
        for geom in list(body.geoms):
            if "collision" in geom.name and geom.group != 5:
                geom.group = 2
                geom.rgba = (
                    [0.15, 0.8, 0.65, 1]
                    if body.name.startswith("g1_0/")
                    else [0.5, 0.4, 1, 1]
                )
            else:
                collision_view.delete(geom)
    used_meshes = {g.meshname for g in collision_view.geoms if g.meshname}
    for mesh in list(collision_view.meshes):
        if mesh.name not in used_meshes:
            collision_view.delete(mesh)
    used_files = {m.file for m in collision_view.meshes}
    used_files.update(t.file for t in collision_view.textures if t.file)
    collision_view.assets = {
        k: v for k, v in collision_view.assets.items() if k in used_files
    }
    module.to_zip_deflated(collision_view, str(output / "collisions.mjz"))
    for path in (ROOT / "fighter/web").iterdir():
        shutil.copyfile(path, output / path.name)


class LiveSimulation:
    def __init__(self, world, policy_path=None):
        self.world = world
        self.selector = None
        self.demo_skills = []
        self.next_demo_step = 0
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
                        if (
                            self.demo_skills
                            and self.world.steps >= self.next_demo_step
                            and self.world.ready(0)
                        ):
                            skill = self.demo_skills.pop(0)
                            self.world.command(0, skill)
                            self.next_demo_step = (
                                self.world.steps
                                + len(self.world.clips[skill]["joint_pos"])
                                + 25
                            )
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
            # Yield even when GPU readback misses the real-time deadline, so HTTP
            # state and pause/reset requests cannot starve behind the physics lock.
            self.stop.wait(max(0.001, 0.02 - (time.monotonic() - start)))

    def state(self):
        with self.lock:
            return dict(
                qpos=self.world.data.qpos.tolist(),
                backend=self.world.backend,
                contacts=self.world.contacts,
                last_contact=self.world.last_contact,
                peak_contact_force_n=self.world.peak_contact_force,
                contact_impulse_ns=self.world.contact_impulse_ns,
                separation_m=float(
                    abs(self.world.data.qpos[36] - self.world.data.qpos[0])
                ),
                contact_demo_active=bool(self.demo_skills)
                or self.world.steps < self.next_demo_step,
                time=self.world.steps * 0.02,
                skills=[
                    n
                    for n in (
                        "hold",
                        "guard",
                        "left_punch",
                        "right_punch",
                        "left_kick",
                        "right_kick",
                        "step_forward",
                        "step_back",
                    )
                    if n in self.world.clips
                ],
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
            elif kind == "contact_demo":
                self.world.reset(
                    0.55
                    if self.world.robot_model in ("boxing_cad", "boxing_agile")
                    else 0.65
                )
                self.demo_skills = ["left_punch", "right_punch", "right_kick"]
                self.next_demo_step = 50
                self.error = None
                self.paused = False
                accepted = True
            elif kind == "pause":
                self.paused = not self.paused
                accepted = True
            elif kind == "reset":
                separation = float(
                    message.get(
                        "separation",
                        0.55
                        if self.world.robot_model in ("boxing_cad", "boxing_agile")
                        else 0.65,
                    )
                )
                self.demo_skills = []
                self.next_demo_step = 0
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
    parser.add_argument(
        "--robot",
        choices=["benchmark", "boxing", "boxing_cad", "boxing_agile"],
        default="boxing_agile",
    )
    parser.add_argument("--backend", choices=["mjlab", "mujoco"], default="mjlab")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--separation", type=float)
    args = parser.parse_args()
    world = World(robot_model=args.robot, backend=args.backend, device=args.device)
    world.reset(
        args.separation
        if args.separation is not None
        else (0.55 if args.robot in ("boxing_cad", "boxing_agile") else 0.65)
    )
    build(world, args.output)
    if not args.build_only:
        serve(world, args.output, args.port, not args.no_browser, args.policy)
