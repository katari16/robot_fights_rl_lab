"""Paired GigaBrain versus specialist rollouts on the mode 15 boxing G1."""

import argparse
import hashlib
import io
import json
from dataclasses import asdict, replace

import numpy as np

from fighter.controller import Controller
from fighter.league.balance_env import ZERO, BalanceWorld, scenario
from fighter.specialists import SKILLS, STORE, run_name
from fighter.specialists.controller import SUPPORT, Actor, Handoff
from fighter.specialists.impact import OBJECTIVE, cases, opponent_panel, summarize
from fighter.specialists.train import atomic_json, reference

VERSION = 1
DEV = 1_710_000_000
FINAL = 1_720_000_000
LIMB = dict(zip(SKILLS, ("left_hand", "right_hand", "right_foot"), strict=True))


def panel(skill, final=False):
    first = (FINAL if final else DEV) + 1000 * SKILLS.index(skill)
    return [
        scenario(
            first + j, skill, "front", mode="clean" if j % 3 == 2 else "resistance"
        )
        for j in range(24 if final else 6)
    ]


def paired(world, actor, case, record=None, *, tempo=None, clip=None):
    """Use matched lanes, including GigaBrain warmup, delays and initial disturbance."""
    skill = case.skill
    policy = world.controllers[0].policy
    if actor is not None:
        if skill != actor.skill or tempo is not None or clip is not None:
            raise ValueError("Wrong movement for this trial")
        ctrl = Handoff(
            policy,
            world.clips,
            actor,
            lambda: world.data.xmat[world.torso[1]].reshape(3, 3),
        )
        tempo = actor.reference["tempo"]
    q = reference(skill, tempo)[0] if clip is None else clip
    if actor is None:
        library = dict(world.clips)
        library[skill] = {
            "joint_pos": q[:, 7:],
            "body_pos": q[:, :3],
            "body_quat": q[:, 3:7],
        }
        ctrl = Controller(policy, library)
    elif len(q) != actor.frames:
        raise ValueError("Export does not match the reference duration")
    world.controllers[1] = ctrl
    world.begin(replace(case, skill="hold"), (ZERO, ZERO))
    rng = np.random.default_rng(case.seed + 11)
    warmup = int(rng.integers(45, 80))
    perturbation = rng.uniform([-18, -8, 0], [18, 8, 0])
    for tick in range(warmup):
        world.step([perturbation, perturbation] if 10 <= warmup - tick <= 15 else None)
    if world.impulse.any() or not all(world.ready(i) for i in range(2)):
        raise ValueError("Invalid stance before handoff")
    world.steps = 0
    world.clear_contacts()
    for i in range(2):
        if not world.command(i, skill):
            raise RuntimeError("Handoff rejected")
    original = world.clips[skill]["joint_pos"]
    shorter = q[:, 7:]
    base, result = world.rollout(case, (original, shorter), record)
    for i, row in enumerate((base, result)):
        prefix = LIMB[skill]
        row["limb_ns"] = float(
            sum(v for k, v in world.link_impulses[i].items() if k.startswith(prefix))
        )
        row["limb_tick"] = min(
            (v for k, v in row["first_link_ticks"].items() if k.startswith(prefix)),
            default=-1,
        )
        if case.mode == "resistance" and row["limb_ns"] <= 0.1:
            row["passed"] = False
        row["returned"] = bool(
            ctrl.returned if i and actor is not None else not world.controllers[i].busy
        )
        row["passed"] = bool(row["passed"] and row["returned"])
    return {
        "case": asdict(case),
        "warmup": warmup,
        "push_n": perturbation.tolist(),
        "control_ticks": ctrl.tick if actor is not None else len(shorter),
        "base": base,
        "actor": result,
    }


def summary(rows, key):
    a = [r[key] for r in rows]
    valid = [
        r[key] for r in rows if r["case"]["mode"] == "resistance" and r[key]["passed"]
    ]
    return {
        "trials": len(a),
        **{
            k: sum(x[k] for x in a)
            for k in ("passed", "valid", "upright", "reached", "returned", "settled")
        },
        "mean_rmse": float(np.mean([x["rmse"] for x in a])),
        "peak_speed_ratio": max(x["speed_ratio"] for x in a),
        "peak_limit_excess_rad": max(x["limit_excess_rad"] for x in a),
        "pad_passes": len(valid),
        "median_touch_s": float(np.median([x["limb_tick"] / 50 for x in valid]))
        if valid
        else None,
        "median_limb_ns": float(np.median([x["limb_ns"] for x in valid]))
        if valid
        else None,
    }


def passes_pad(report):
    s = report["summary"]["actor"]
    return s["trials"] == 6 and s["passed"] == 6 and s["pad_passes"] == 4


def rank(report):
    """Rank by opponent impulse including misses. Reject incomplete or unstable panels."""
    if report.get("objective") != OBJECTIVE or not passes_pad(report):
        return None
    rows = report.get("opponent", {}).get("matches", [])
    if [(r["seed"], r["gap_m"], r["stance"], r["side"]) for r in rows] != cases():
        return None
    result = summarize(rows)
    if result["stable"] != len(rows) or result["mean_forward_ns"] <= 0:
        return None
    return (
        -result["mean_forward_ns"],
        -result["hits"],
        report["summary"]["actor"]["mean_rmse"],
    )


def evaluate(skill, run, final=False, *, assisted=False):
    source = run
    if assisted:
        run = run.parent / ("assisted_" + skill)
        run.mkdir(exist_ok=True)
    best = run / "best.json"
    if final:
        if (run / "final.json").exists():
            raise ValueError("Final panel already evaluated")
        info = json.loads(best.read_text())
        if info["version"] != VERSION or rank(info) is None:
            raise ValueError("No qualified development actor")
        path = run / info["snapshot"]
    else:
        path = source / "actor.npz"
    raw = path.read_bytes()
    fingerprint = hashlib.sha256(raw).hexdigest()
    if final and fingerprint != info["sha256"]:
        raise ValueError("Selected weights changed")
    actor = Actor(io.BytesIO(raw))
    actor.support = SUPPORT if assisted else None
    if actor.skill != skill:
        raise ValueError("Unexpected checkpoint")
    cases = panel(skill, final)
    world = BalanceWorld()
    rows = [paired(world, actor, case) for case in cases]
    report = {
        "version": VERSION,
        "objective": OBJECTIVE,
        "support": actor.support,
        "iteration": actor.iteration,
        "skill": skill,
        "sha256": fingerprint,
        "panel": "final" if final else "development",
        "parity_error": actor.parity_error,
        "summary": {key: summary(rows, key) for key in ("base", "actor")},
        "matches": rows,
    }
    if final or passes_pad(report):
        report["opponent"] = opponent_panel(skill, actor, final)
        print("Opponent", report["opponent"]["summary"], flush=True)
    print(skill, actor.iteration, report["summary"], flush=True)
    if final:
        report["snapshot"] = info["snapshot"]
        atomic_json(run / "final.json", report)
        return report
    folder = run / "dev"
    folder.mkdir(exist_ok=True)
    prev = json.loads(best.read_text()) if best.exists() else None
    selected = rank(report) is not None and (
        not prev or rank(prev) is None or rank(report) < rank(prev)
    )
    # Preserve the first export for reproducible before/after replays.
    if selected or not any(folder.glob("*.npz")):
        snapshot = folder / f"{actor.iteration:07d}.npz"
        snapshot.write_bytes(raw)
        report["snapshot"] = str(snapshot.relative_to(run))
    atomic_json(folder / f"{actor.iteration:07d}.json", report)
    if selected:
        atomic_json(best, report)
    atomic_json(run / "latest.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("skill", choices=SKILLS)
    p.add_argument("--entry", action="store_true")
    p.add_argument("--impact", action="store_true")
    p.add_argument("--assisted", action="store_true")
    p.add_argument(
        "--final",
        action="store_true",
        help="Run once after freezing the selected policy",
    )
    args = p.parse_args()
    evaluate(
        args.skill,
        STORE / run_name(args.skill, args.entry, args.impact or args.assisted),
        args.final,
        assisted=args.assisted,
    )
