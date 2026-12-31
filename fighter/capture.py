"""Episode recording for human skill control; no hardware commands."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class Recorder:
    """One reset-to-terminal episode. Commands retain pre-command observations."""

    def __init__(
        self, directory, world, observer, source, opponent, seed, session_id=None
    ):
        if source not in ("human_gamepad", "human_keyboard", "scripted_test"):
            raise ValueError("Unknown recording source")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.path = Path(directory) / (stamp + "_" + uuid.uuid4().hex[:8])
        self.path.mkdir(parents=True, exist_ok=False)
        self.world, self.observer = world, observer
        self.source = source
        self.states, self.steps, self.events = [], [], []
        self.closed = False
        self.metadata = {
            "schema": "g1-skill-episodes-v1",
            "source": source,
            "created_utc": stamp,
            "episode_id": self.path.name,
            "session_id": session_id or self.path.name,
            "backend": world.backend,
            "robot_model": world.robot_model,
            "controller": "GigaBrain-WBC-0.5",
            "opponent": opponent,
            "actuator_seed": seed,
            "skill_names": list(observer.names),
            "control_hz": 50,
            "physics_hz": 200,
            "observation_note": "SkillFightEnv.observe; includes privileged simulated opponent and root state.",
            "action_note": "Commands are event driven; -1 means no new request, not the hold skill.",
            "hardware_validated": False,
            "loaded_clips_sha256": {
                name: hashlib.sha256(
                    b"".join(
                        key.encode() + np.asarray(clip[key], dtype="<f8").tobytes()
                        for key in ("body_pos", "body_quat", "joint_pos")
                    )
                ).hexdigest()
                for name, clip in world.clips.items()
            },
            "joint_names": [
                world.model.joint(j).name for j in world.model.actuator_trnid[:, 0]
            ],
            "motor_delay_steps": world.motors.delay.tolist() if world.motors else None,
            "model_xml_sha256": hashlib.sha256(
                world.spec.to_xml().encode()
            ).hexdigest(),
            "files_sha256": {
                str(p.relative_to(ROOT)): digest(p)
                for p in [
                    *sorted((ROOT / "fighter/skills").glob("*.npz")),
                    *sorted((ROOT / "fighter/models/gigabrain").glob("*.onnx")),
                    ROOT / "fighter/world.py",
                    ROOT / "fighter/controller.py",
                    ROOT / "fighter/env.py",
                    ROOT / "fighter/actuators.py",
                ]
            },
        }
        if opponent.get("path"):
            self.metadata["opponent"]["sha256"] = digest(opponent["path"])
        if opponent.get("timing_path"):
            self.metadata["opponent"]["timing_sha256"] = digest(opponent["timing_path"])
        write_json(self.path / "metadata.json", self.metadata)
        self.event_file = (self.path / "events.jsonl").open("x")
        self.snapshot()

    def snapshot(self):
        w = self.world
        self.observer.decisions = w.steps // 10
        self.states.append(
            {
                "qpos": w.data.qpos.copy(),
                "qvel": w.data.qvel.copy(),
                "observation": np.stack([self.observer.observe(i) for i in range(2)]),
                "action_mask": np.stack([self.observer.masks_for(i) for i in range(2)]),
                "score": w.score.copy(),
                "upright": np.array([w.upright(i) for i in range(2)]),
                "sim_time": float(w.data.time),
            }
        )

    def event(self, kind, **values):
        row = {
            "kind": kind,
            "step": self.world.steps,
            "sim_time": float(self.world.data.time),
            **values,
        }
        self.event_file.write(json.dumps(row, allow_nan=False) + "\n")
        self.event_file.flush()
        self.events.append(row)

    def command(self, player, skill, source, command):
        # Capture the decision context before the controller changes skill/frame.
        self.observer.decisions = self.world.steps // 10
        obs = self.observer.observe(player).tolist()
        mask = self.observer.masks_for(player).tolist()
        accepted = self.world.command(player, skill)
        self.event(
            "command",
            player=player,
            skill=skill,
            accepted=accepted,
            source=source,
            input=command,
            observation=obs,
            action_mask=mask,
        )
        return accepted

    def tick(self):
        w = self.world
        self.steps.append(
            {
                "joint_target": w.last_targets.copy(),
                "applied_torque": np.asarray(w.substep_torque).copy(),
                "decoder_action": np.stack(
                    [c.last_action.copy() for c in w.controllers]
                ),
                "active_skill": np.array(
                    [self.observer.names.index(c.skill) for c in w.controllers]
                ),
                "skill_frame": np.array([c.frame - 1 for c in w.controllers]),
            }
        )
        if w.contacts:
            self.event("contacts", contacts=w.contacts)
        self.snapshot()

    def close(self, reason):
        if self.closed:
            return self.path
        self.closed = True
        n = len(self.steps)
        arrays = {k: np.asarray([s[k] for s in self.states]) for k in self.states[0]}
        if n:
            arrays.update(
                {k: np.asarray([s[k] for s in self.steps]) for k in self.steps[0]}
            )
        arrays["terminated"] = np.zeros(n, bool)
        arrays["truncated"] = np.zeros(n, bool)
        if n:
            arrays["terminated"][-1] = reason == "fall"
            arrays["truncated"][-1] = reason != "fall"
        arrays["reward"] = np.diff(arrays["score"], axis=0).astype(float)
        # Contact counts are raw event increments, not an adversarial reward.
        np.savez_compressed(self.path / "trajectory.npz", **arrays)
        self.event("end", reason=reason)
        self.event_file.close()
        write_json(
            self.path / "summary.json",
            {
                "steps": n,
                "duration_s": n / 50,
                "reason": reason,
                "source": self.source,
                "score": self.world.score.tolist(),
                "upright": [self.world.upright(i) for i in range(2)],
                "trajectory_sha256": digest(self.path / "trajectory.npz"),
                "events_sha256": digest(self.path / "events.jsonl"),
                "metadata_sha256": digest(self.path / "metadata.json"),
                "human_commands": sum(
                    e["kind"] == "command" and e["source"].startswith("human_")
                    for e in self.events
                ),
            },
        )
        return self.path


def verify(path):
    path = Path(path)
    summary = json.loads((path / "summary.json").read_text())
    meta = json.loads((path / "metadata.json").read_text())
    if meta["schema"] != "g1-skill-episodes-v1":
        raise ValueError("Unknown recording schema")
    for name in ("trajectory", "events", "metadata"):
        suffix = {"trajectory": ".npz", "events": ".jsonl", "metadata": ".json"}[name]
        if digest(path / (name + suffix)) != summary[name + "_sha256"]:
            raise ValueError(f"Changed {name} file")
    with np.load(path / "trajectory.npz", allow_pickle=False) as data:
        n = summary["steps"]
        states = {
            "qpos": (72,),
            "qvel": (70,),
            "observation": (2, 103 + len(meta["skill_names"])),
            "action_mask": (2, len(meta["skill_names"])),
            "score": (2,),
            "upright": (2,),
            "sim_time": (),
        }
        steps = {"terminated": (), "truncated": (), "reward": (2,)}
        if n:
            steps.update(
                joint_target=(58,),
                applied_torque=(4, 58),
                decoder_action=(2, 29),
                active_skill=(2,),
                skill_frame=(2,),
            )
        for fields, length in ((states, n + 1), (steps, n)):
            if any(
                data[key].shape != (length, *shape) for key, shape in fields.items()
            ):
                raise ValueError("Broken transition alignment")
        if n and (data["terminated"].sum() + data["truncated"].sum() != 1):
            raise ValueError("An episode must have exactly one final boundary")
        for key in data.files:
            if not np.isfinite(data[key]).all():
                raise ValueError(f"Nonfinite {key}")
        if n and (
            not np.allclose(
                np.diff(data["sim_time"]),
                0.02,
                rtol=0,
                atol=max(2e-6, float(data["sim_time"][-1]) * 5e-7),
            )
            or not (data["terminated"][-1] ^ data["truncated"][-1])
        ):
            raise ValueError("Invalid timebase or episode boundary")
    return {"episode": path.name, **summary, "schema": meta["schema"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument(
        "--replay", type=Path, help="Export measured poses for fighter.render"
    )
    args = parser.parse_args()
    print(json.dumps(verify(args.episode), indent=2))
    if args.replay:
        meta = json.loads((args.episode / "metadata.json").read_text())
        with np.load(args.episode / "trajectory.npz", allow_pickle=False) as data:
            # State 0 precedes action 0; each video frame is a recorded state.
            if len(data["qpos"]) < 2:
                raise ValueError("An empty episode has no action to replay")
            names = meta["skill_names"]
            active = np.array(
                [[names[int(i)] for i in row] for row in data["active_skill"]]
            )
            active = np.vstack([active[:1], active])
            np.savez_compressed(
                args.replay,
                qpos=data["qpos"],
                fps=[50],
                score=data["score"],
                active=active,
                robot_model=meta["robot_model"],
                label=meta["source"] + " / measured physics",
            )


if __name__ == "__main__":
    main()
