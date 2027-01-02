"""Compare hand-specific defense with frozen Pursuit on paired physical starts."""

import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import mujoco
import mujoco_warp
import numpy as np
import torch
import warp

from .arena import gpu
from .build_referee import REVISION
from .eval_counter import CHECKPOINT, compare, describe, summary, weight_sha
from .referee import ReferenceMatch
from .tactics import IMPACT, REVISED, Counter, Frozen, duel, starts

PURSUIT = CHECKPOINT.with_name("pursuit12.json")
APPROACHES = [
    (24, 0.50, 0.61),
    (23, 0.425, 0.56),
    (20, 0.43, 0.57),
    (27, 0.75, 0.91),
    (21, 0.46, 0.54),
]
MODES = ("stationary", "pursuit", "cover", "lean", "left_off", "left_delay")


def settings(names, params, count):
    vectors, scales, delays = [], [], []
    for name in names:
        p = params.copy()
        if name == "stationary":
            p[5:7] = [0.0, 0.0]
            p[12:15] = [0.0, 0.0, 0.0]
        elif name == "cover":
            p[5:7] = [0.0, 0.0]
        elif name == "lean":
            p[5] = 0.0
            p[13:15] = [0.0, 0.0]
        vectors.extend([p] * count)
        scales.extend([0.0 if name == "left_off" else 1.0] * count)
        delays.extend([0.16 if name == "left_delay" else 0.0] * count)
    return vectors, {"left_scale": scales, "left_start": delays}


def run(
    output,
    seed,
    pairs,
    modes,
    fight=False,
    opponent="impact",
    steps=600,
    diagnostics=False,
):
    output.mkdir(parents=True, exist_ok=False)
    begun = time.time()
    params = json.loads(PURSUIT.read_text())["params"]
    manifest = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_sha256": {
            p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in ("fighter/planner/tactics.py", __file__)
        },
        "hypothesis": "Reduce left-hand response without losing right-hand defense",
        "seed": seed,
        "pairs": pairs,
        "modes": modes,
        "fight": fight,
        "opponent": opponent if fight else "fixed requested attacks",
        "steps": steps if fight else 95,
        "status": "running",
        "diagnostics": diagnostics,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "mujoco": mujoco.__version__,
        "mujoco_warp": mujoco_warp.__version__,
        "warp": warp.__version__,
        "checkpoint": str(CHECKPOINT),
        "weights": weight_sha(CHECKPOINT),
        "params": params,
        "referee": REVISION,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rng = np.random.default_rng(seed)
    if fight:
        cases = starts(pairs, seed)
        count = pairs * 2
    else:
        gap = np.concatenate([rng.uniform(lo, hi, pairs) for _, lo, hi in APPROACHES])
        cases = (
            gap,
            rng.integers(10**6, 10**7, len(gap)),
            rng.uniform(-0.12, 0.12, len(gap)),
        )
        count = len(gap) * 2
        steps = 95
    n = count * len(modes)
    match = ReferenceMatch(n, max(250, steps), diagnostics=diagnostics)
    match.start(*(np.tile(np.repeat(a, 2), len(modes)) for a in cases))
    idx = torch.arange(n, device=match.device)
    own = idx * 2 + idx % 2
    vectors, defense = settings(modes, params, count)
    policy = Counter(match, own, CHECKPOINT, vectors, defense=defense)

    def player(obs, mask):
        actions = policy(obs, mask)
        return actions if fight else torch.zeros_like(actions)

    if fight:
        rival_path = {"impact": IMPACT, "revised": REVISED}[opponent]
        rival = Frozen(rival_path, n)
        manifest["opponent_weights"] = weight_sha(rival_path)
    else:
        choices = torch.tensor([a for a, _, _ in APPROACHES], device=match.device)
        choices = choices.repeat_interleave(2 * pairs).repeat(len(modes))

        def rival(obs):
            scores = obs.new_zeros(n, 33)
            if not rival.sent:
                scores[idx, choices] = 1.0
                rival.sent = True
            return scores

        rival.sent = False
    if not fight:
        initial_obs, initial_mask, _ = match.observe()
        allowed = initial_mask[own ^ 1, choices]
        if not allowed.all():
            bad = torch.where(~allowed)[0]
            detail = {
                "indices": bad.cpu().tolist(),
                "choices": choices[bad].cpu().tolist(),
                "gaps": (2 * initial_obs[own[bad] ^ 1, 208]).cpu().tolist(),
            }
            manifest.update(
                status="failed", failure="Requested attack is masked", details=detail
            )
            (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            raise RuntimeError(f"Requested attack is masked: {detail}")
    x = duel(match, own, player, rival, steps, record=True)
    if not fight and not np.all(
        x[np.arange(n), 1, 89 - np.arange(n) % 2] == choices.cpu().numpy()
    ):
        np.savez_compressed(output / "failed.npz", trace=x)
        manifest.update(status="failed", failure="Requested probe did not launch")
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        raise RuntimeError("Requested probe did not launch")
    report = {
        "manifest": manifest,
        "summary": {},
        "bouts": {},
        "paired": {},
        "per_attack": {},
    }
    for i, name in enumerate(modes):
        block = x[i * count : (i + 1) * count]
        rows = [describe(y, j % 2) for j, y in enumerate(block)]
        report["bouts"][name] = rows
        report["summary"][name] = summary(rows)
        if not fight:
            report["per_attack"][name] = {
                str(a): summary(rows[j * 2 * pairs : (j + 1) * 2 * pairs])
                for j, (a, _, _) in enumerate(APPROACHES)
            }
        np.savez_compressed(output / (name + ".npz"), trace=block)
        print(name, json.dumps(report["summary"][name]), flush=True)
    for name in modes:
        if name == "pursuit":
            continue
        baseline = report["bouts"]["pursuit"]
        rows = report["bouts"][name]
        report["paired"][name] = compare(rows, baseline)
        if not fight:
            report["paired"][name]["per_attack"] = {
                str(a): compare(
                    rows[j * 2 * pairs : (j + 1) * 2 * pairs],
                    baseline[j * 2 * pairs : (j + 1) * 2 * pairs],
                )
                for j, (a, _, _) in enumerate(APPROACHES)
            }
        report["paired"][name]["prevented"] = [
            j
            for j, (a, b) in enumerate(zip(rows, baseline))
            if a["against"] == 0 < b["against"]
        ]
        report["paired"][name]["introduced"] = [
            j
            for j, (a, b) in enumerate(zip(rows, baseline))
            if b["against"] == 0 < a["against"]
        ]
    (output / "joint_events.json").write_text(
        json.dumps(match.a.joint_report(), indent=2) + "\n"
    )
    manifest.update(
        status="complete",
        elapsed_seconds=time.time() - begun,
        worlds=n,
        transitions=n * steps,
        physics_substeps=n * (steps + 50) * 10,
        motion_sha256=match.a.repertoire.digest,
        physics=match.a.check(),
        starts=np.stack(cases, 1).tolist(),
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--pairs", type=int, default=16)
    p.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    p.add_argument("--fight", action="store_true")
    p.add_argument("--diagnostics", action="store_true")
    p.add_argument("--opponent", choices=("impact", "revised"), default="impact")
    p.add_argument("--steps", type=int, default=600)
    args = p.parse_args()
    if (
        args.pairs < 1
        or args.steps < 1
        or "pursuit" not in args.modes
        or len(set(args.modes)) != len(args.modes)
    ):
        p.error("Use positive pairs and steps, unique modes, and a pursuit control")
    with gpu():
        try:
            run(
                args.output,
                args.seed,
                args.pairs,
                args.modes,
                args.fight,
                args.opponent,
                args.steps,
                args.diagnostics,
            )
        except Exception as error:
            manifest_path = args.output / "manifest.json"
            if manifest_path.exists() and not isinstance(error, FileExistsError):
                manifest = json.loads(manifest_path.read_text())
                manifest.update(status="failed", failure=str(error))
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            raise
