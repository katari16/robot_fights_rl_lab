"""Train an isolated PPO skill selector after all three specialists pass development."""

import argparse
import fcntl
import hashlib
import io
import json
import time

import numpy as np

from fighter.league.arena import contract, make_arena
from fighter.league.rollouts import Bouts, aggregate, anchors
from fighter.specialists import SKILLS, STORE
from fighter.specialists.controller import SUPPORT, Actor, Handoff
from fighter.specialists.evaluate import VERSION, panel, passes_pad, rank
from fighter.specialists.impact import OBJECTIVE, ImpactEnv, cases, summarize
from fighter.specialists.manage import experiments, paused, read
from fighter.specialists.train import atomic_json, reference

TEMPOS = {"left_punch": 1.50, "right_punch": 1.50, "right_kick": 1.30}


def retimed_arena(tempos=None, mirror=False):
    """Keep the original controller and change only the requested reference times."""
    env = make_arena() if tempos is None else ImpactEnv()
    for skill, tempo in (TEMPOS if tempos is None else tempos).items():
        if mirror and skill == "right_punch":
            from fighter.specialists.mirror import mirrored

            q = mirrored(tempo)
        elif tempo == 1.0:
            continue
        else:
            q, _ = reference(skill, tempo)
        env.world.clips[skill] = {
            "joint_pos": q[:, 7:],
            "body_pos": q[:, :3],
            "body_quat": q[:, 3:7],
        }
    return env


def tempo_manifest():
    for name, tempo in TEMPOS.items():
        row = read(STORE / "tempo" / f"{name}_{tempo:.2f}.json")
        if (
            not row
            or row.get("version") != VERSION
            or row.get("tempo") != tempo
            or row["skill"] != name
            or not passes_pad(row)
            or [r["case"]["seed"] for r in row["matches"]]
            != [c.seed for c in panel(name)]
        ):
            return None
    return {"league": contract(), "tempos": TEMPOS}


def impact_manifest():
    """Freeze the largest measured impulse per attempt among gated references."""
    report = read(STORE / "opponent.json")
    if report.get("objective") != OBJECTIVE or report.get("league") != contract():
        return None
    chosen = {}
    for skill in SKILLS:
        options = {}
        for key, row in report["skills"][skill].items():
            matches = row["matches"]
            if [
                (r["seed"], r["gap_m"], r["stance"], r["side"]) for r in matches
            ] != cases():
                return None
            result = summarize(matches)
            if result["stable"] != len(matches) or result["mean_forward_ns"] <= 0:
                continue
            tempo = float(key)
            control = read(STORE / "tempo" / f"{skill}_{max(1.3, tempo):.2f}.json")
            if (
                not control
                or control["version"] != VERSION
                or control["skill"] != skill
                or control["tempo"] != max(1.3, tempo)
                or [r["case"]["seed"] for r in control["matches"]]
                != [c.seed for c in panel(skill)]
            ):
                return None
            check = control["summary"]["base" if tempo == 1.0 else "actor"]
            if passes_pad({"summary": {"actor": check}}):
                options[tempo] = result["mean_forward_ns"]
        if not options:
            return None
        chosen[skill] = max(options, key=options.get)
    return {"league": contract(), "tempos": chosen, "objective": OBJECTIVE}


def mirror_manifest():
    from fighter.specialists.mirror import SKILL, digest, mirrored

    spec = impact_manifest()
    report = read(STORE / "mirror.json")
    if (
        not spec
        or report.get("objective") != OBJECTIVE
        or report.get("league") != contract()
    ):
        return None
    available = {}
    for key, row in report["candidates"].items():
        if not passes_pad(row):
            continue
        if row["sha256"] != digest(mirrored(float(key))) or [
            r["case"]["seed"] for r in row["matches"]
        ] != [c.seed for c in panel(SKILL)]:
            return None
        score = rank({**row, "objective": OBJECTIVE})
        if score is not None:
            available[key] = score
    if not available:
        return None
    key = min(available, key=available.get)
    original = read(STORE / "opponent.json")["skills"][SKILL][
        f"{spec['tempos'][SKILL]:.2f}"
    ]
    if -available[key][0] <= summarize(original["matches"])["mean_forward_ns"]:
        return None
    spec["tempos"][SKILL] = float(key)
    spec["mirror_sha256"] = report["candidates"][key]["sha256"]
    return spec


def candidates():
    selections = {}
    for name, skill, *_ in experiments():
        report = read(STORE / name / "best.json")
        if not report:
            continue
        if (
            report["version"] != VERSION
            or report["skill"] != skill
            or report["panel"] != "development"
            or [r["case"]["seed"] for r in report["matches"]]
            != [c.seed for c in panel(skill)]
        ):
            raise ValueError("Incompatible development panel")
        score = rank(report)
        if score is not None and (
            skill not in selections or score < tuple(selections[skill]["rank"])
        ):
            selections[skill] = {
                "run": name,
                "snapshot": report["snapshot"],
                "sha256": report["sha256"],
                "iteration": report["iteration"],
                "support": report.get("support"),
                "rank": list(score),
            }
    if set(selections) != set(SKILLS):
        return None
    return {"league": contract(), "skills": selections, "objective": OBJECTIVE}


def arena_with(actors):
    """Both players get the same frozen specialists with independent policy histories."""
    env = ImpactEnv()
    world = env.world
    for side, base in enumerate(world.controllers):

        def torso(i=side):
            return world.data.xmat[world.torso[i]].reshape(3, 3)

        world.controllers[side] = Handoff(base.policy, world.clips, actors, torso)
    return env


def load_actors(spec):
    if spec["league"] != contract() or set(spec["skills"]) != set(SKILLS):
        raise ValueError("Skill library or league changed")
    actors = {}
    for skill, meta in spec["skills"].items():
        raw = (STORE / meta["run"] / meta["snapshot"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
            raise ValueError("Specialist changed")
        actor = Actor(io.BytesIO(raw))
        actor.support = meta.get("support")
        if actor.support not in (None, SUPPORT):
            raise ValueError("Unknown handoff")
        if actor.skill != skill or actor.iteration != meta["iteration"]:
            raise ValueError("Unexpected specialist")
        actors[skill] = actor
    return actors


def configuration(tempo=False, impact=False, mirror=False):
    if mirror:
        return "mirror_selector", mirror_manifest
    if impact:
        return "impact_selector", impact_manifest
    if tempo:
        return "tempo_selector", tempo_manifest
    return "selector", candidates


def train(workers=8, batches=1000, tempo=False, impact=False, mirror=False):
    label, build = configuration(tempo, impact, mirror)
    out = STORE / label
    out.mkdir(exist_ok=True, parents=True)
    until = read(STORE / "window.json")["until"]
    with (out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if paused() or time.time() >= until:
            return
        manifest = out / "manifest.json"
        spec = read(manifest) or build()
        if not spec:
            raise SystemExit("Waiting for all three development passes")
        if tempo or impact or mirror:
            if spec != build():
                raise ValueError("Retimed skill library changed")
            arena = retimed_arena(None if tempo else spec["tempos"], mirror)
        else:
            if spec.get("objective") != OBJECTIVE:
                raise ValueError("Incompatible selector reward")
            arena = arena_with(load_actors(spec))
        if not manifest.exists():
            atomic_json(manifest, spec)
        pool = Bouts(workers, arena=arena)
        try:
            optimize(pool, out, spec, until, batches)
        finally:
            pool.close()


def metrics_for(matches):
    summary = aggregate(matches)
    if "delivered" not in matches[0]:
        return summary
    for label in ("delivered", "received"):
        rows = [s for m in matches for s in m[label]]
        summary[label] = {
            "attempts": len(rows),
            "hits": sum(s["first_s"] is not None for s in rows),
            "forward_ns_per_bout": sum(s["forward_ns"] for s in rows) / len(matches),
            "forward_ns_per_attempt": sum(s["forward_ns"] for s in rows)
            / max(1, len(rows)),
            "mean_peak_n": sum(s["peak_n"] for s in rows) / max(1, len(rows)),
        }
    return summary


def optimize(pool, out, spec, until, batches):
    import torch

    from fighter.league.learn import PPO, weights

    torch.set_num_threads(1)
    torch.manual_seed(1761)
    fixed = anchors()
    learner = PPO(fixed["reference"])
    step = 0
    resume = out / "resume.pt"
    if resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=True)
        if ck["spec"] != spec:
            raise ValueError("Frozen specialists changed")
        learner.restore(ck["learner"])
        step = ck["step"]
        torch.set_rng_state(ck["rng"])
    while step < batches and time.time() < until and not paused():
        actor = weights(learner.actor)
        # Each pair swaps starting sides with the same seed. No development
        # or final evaluation seeds are included in these training bouts.
        choices = ["self", "reference", "previous", "random", *SKILLS, "self"]
        tasks = [
            (
                actor,
                rival,
                actor if rival == "self" else fixed[rival],
                1_730_000_000 + 16 * step + i,
                side,
                -1.0,
                15,
            )
            for i, rival in enumerate(choices)
            for side in range(2)
        ]
        episodes, records = zip(*pool.play(tasks), strict=True)
        metrics = learner.update(episodes)
        step += 1
        status = {
            "step": step,
            "bouts": step * len(tasks),
            "complete": step >= batches,
            "metrics": metrics,
            "training": metrics_for(records),
            "updated": int(time.time()),
        }
        if step == 1 or step % 25 == 0 or step == batches:
            evaluation = [
                (
                    weights(learner.actor),
                    rival,
                    fixed[rival],
                    1_740_000_000 + i,
                    side,
                    0.0,
                    15,
                )
                for i, rival in enumerate(
                    ("reference", "previous", "scripted", "random", *SKILLS)
                )
                for side in range(2)
            ]
            matches = [record for _, record in pool.play(evaluation)]
            status["development"] = metrics_for(matches)
            atomic_json(
                out / f"dev_{step:06}.json",
                {"step": step, "summary": status["development"], "matches": matches},
            )
            target = out / f"step_{step:06}.npz"
            with target.with_suffix(".tmp").open("wb") as file:
                np.savez(
                    file,
                    specialist_manifest=json.dumps(spec),
                    **{f"p{i}": w for i, w in enumerate(weights(learner.actor))},
                )
            target.with_suffix(".tmp").replace(target)
        tmp = resume.with_suffix(".part")
        torch.save(
            {
                "spec": spec,
                "step": step,
                "learner": learner.save(),
                "rng": torch.get_rng_state(),
            },
            tmp,
        )
        tmp.replace(resume)
        atomic_json(out / "status.json", status)
        print(json.dumps(status, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batches", type=int, default=1000)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--impact", action="store_true")
    group.add_argument("--mirror", action="store_true")
    group.add_argument(
        "--tempo",
        action="store_true",
        help="Control experiment using only retimed GigaBrain references",
    )
    train(**vars(p.parse_args()))
