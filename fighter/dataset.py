"""Build episode-separated state transitions for later imitation learning."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fighter.capture import verify, write_json


def export(source, output, include_scripted=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = []
    for path in sorted(Path(source).glob("*/summary.json")):
        episode = path.parent
        meta = json.loads((episode / "metadata.json").read_text())
        if not include_scripted and not meta["source"].startswith("human_"):
            continue
        summary = verify(episode)
        if not summary["steps"]:
            continue
        # Entire browser sessions share a split; adjacent bouts cannot leak.
        session = meta["session_id"]
        split = (
            "validation"
            if int(hashlib.sha256(session.encode()).hexdigest()[:8], 16) % 5 == 0
            else "train"
        )
        target = output / split
        target.mkdir(exist_ok=True)
        commands = [
            json.loads(line)
            for line in (episode / "events.jsonl").read_text().splitlines()
        ]
        decisions = [
            e
            for e in commands
            if e["kind"] == "command" and e["player"] == 0 and e["accepted"]
        ]
        with np.load(episode / "trajectory.npz", allow_pickle=False) as data:
            np.savez_compressed(
                target / (episode.name + ".npz"),
                observation=data["observation"][:-1, 0],
                next_observation=data["observation"][1:, 0],
                action_mask=data["action_mask"][:-1, 0],
                active_skill=data["active_skill"][:, 0],
                joint_target=data["joint_target"][:, :29],
                terminated=data["terminated"],
                truncated=data["truncated"],
                score_increment=data["reward"][:, 0],
                decision_step=np.asarray(
                    [e["step"] for e in decisions], dtype=np.int64
                ),
                decision_observation=np.asarray(
                    [e["observation"] for e in decisions], dtype=np.float32
                ).reshape(-1, data["observation"].shape[-1]),
                decision_action=np.asarray(
                    [meta["skill_names"].index(e["skill"]) for e in decisions],
                    dtype=np.int64,
                ),
                skill_names=np.asarray(meta["skill_names"]),
            )
        manifest.append(
            {
                "episode": episode.name,
                "session": session,
                "split": split,
                "source": meta["source"],
                "steps": summary["steps"],
                "decisions": len(decisions),
                "reason": summary["reason"],
                "trajectory_sha256": summary["trajectory_sha256"],
                "robot_model": meta["robot_model"],
                "backend": meta["backend"],
                "skill_names": meta["skill_names"],
                "loaded_clips_sha256": meta["loaded_clips_sha256"],
            }
        )
    write_json(
        output / "manifest.json",
        {
            "episodes": manifest,
            "note": "active_skill is an executed option, not a fresh human choice every frame. Use decision_* for behavioral cloning. Group by robot, skill order and clip hashes before batching. No learned adversarial reward is included.",
        },
    )
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--include-scripted", action="store_true", help="Test fixtures only")
    a = p.parse_args()
    print(json.dumps(export(a.source, a.output, a.include_scripted), indent=2))
