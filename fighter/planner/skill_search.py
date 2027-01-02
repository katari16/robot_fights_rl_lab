"""Matched two G1 skill trials. Only the reference trajectory varies."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from fighter.specialists.mirror import reflect
from fighter.specialists.train import atomic_json

from . import STORE
from .arena import gpu
from .repertoire import (
    HOOKS,
    REVISED_RIGHT_HOOK,
    Combat,
    arena,
    clips,
    pack,
    references,
    supported_kick,
    swing,
)

ROOT = STORE / "skill_loop"
SKILLS = (
    "left_front_kick",
    "right_hook",
    "right_knee",
    "left_hook",
    "left_side_kick",
    "right_side_kick",
)
RIVALS = ("hold", "left_punch", "right_punch", "left_hook", "right_hook", "guard")
COLUMNS = (
    "hits",
    "received",
    "forward_ns",
    "received_ns",
    "recovered",
    "speed_ratio",
    "limit_rad",
    "saturation",
    "peak_n",
)
VERSION = "g1.exchange.v1"


def proposals(skill, center, count, seed, scale, *, support=False, pitch=False):
    rng = np.random.default_rng(seed)
    if skill.endswith("hook"):
        default = HOOKS[skill] if skill == "left_hook" else REVISED_RIGHT_HOOK
        low = [0.25, 0.65, 0.56, 0.12, -1.62, -1.1, 0.52, 0.025, 30]
        high = [0.68, 1.22, 1.39, 0.75, -0.81, 0.32, 1.14, 0.235, 41]
    else:
        default = (0, 0, 0, 0, 0, 1)
        low = [-0.12, -0.15, -0.14, -0.12, -0.1, 0.92]
        high = [0.12, 0.15, 0.14, 0.12, 0.1, 1.1]
        if pitch:
            low.append(-0.06)
            high.append(0.10)
            if center is None or len(center) == 6:
                center = [*(default if center is None else center), 0.0]
    center = np.array(center if center is not None else default)
    delta = (np.array(high) - low) * scale
    v = np.clip(center + rng.normal(size=(count, len(center))) * delta, low, high)
    if skill.endswith("hook"):
        v[:, -1] = v[:, -1].round()
    elif support:
        # Keep the support ankle reference inside its range. Test shifting some
        # of its roll into the hip while preserving the original endpoints.
        ankle_floor = 0.015 if skill == "left_side_kick" else -0.05
        v[:, 1] = v[:, 1].clip(ankle_floor, 0.12)
        n = count // 2
        v[:n] = center
        v[:n, 1] = np.linspace(0.02, 0.12, n)
        v[:n, 0] = np.clip(center[0] - 0.65 * (v[:n, 1] - center[1]), low[0], high[0])
        if pitch:
            # Compare matched knee bends around the last promising support pose.
            # Leave the remaining candidates free to explore roll and timing.
            v[:n] = center
            v[:n, 6] = np.linspace(
                max(low[6], center[6] - 0.05), min(high[6], center[6] + 0.05), n
            )
            v[:n, 1] = v[:n, 1].clip(ankle_floor, 0.12)
    return v.round(4).tolist()


def trajectories(skill, params):
    raw = clips()
    base = pack(raw["hold"])[0].copy()
    base[22:] = pack(raw["guard"])[55, 22:]
    base[[22, 29]] = 0.02
    base[[23, 30]] = 0.25, -0.25
    base[[25, 32]] = -0.15
    source = references(base[22:], revised=True)[skill]
    mirror = reflect if skill.startswith("right") else lambda q: q
    return [
        source.copy()
        if p is None
        else mirror(swing(base, p[:-1], frames=int(p[-1])))
        if skill.endswith("hook")
        else mirror(supported_kick(mirror(source), p))
        for p in params
    ]


def cases(skill, trials, seed):
    if trials < 2 or trials % 2:
        raise ValueError("Both seats required")
    rng = np.random.default_rng(seed)
    n = trials // 2
    low, high = (0.335, 0.39) if skill == "right_knee" else (0.495, 0.64)

    def pair(values):
        return np.repeat(values, 2)

    return {
        "gap": pair(rng.uniform(low, high, n)),
        "yaw": pair(rng.uniform(-0.12, 0.12, n)),
        "delays": pair(rng.integers(10**6, 10**7, n)),
        "side": np.arange(trials) % 2,
        "rival": pair(rng.permutation(np.arange(n) % len(RIVALS))),
        "offset": pair(
            rng.integers(0, 27 if "kick" in skill or "knee" in skill else 10, n)
        ),
    }


def measure(skill, params, trials, seed):
    poses = trajectories(skill, params)
    motions = {f"{skill}@{i}": q for i, q in enumerate(poses)}
    c = cases(skill, trials, seed)
    size = trials * len(params)
    a = arena(size, motions, revised=True)
    m = Combat(a)
    k = np.arange(size) % trials
    m.start(c["gap"][k], c["delays"][k], c["yaw"][k])
    own = torch.as_tensor(np.arange(size) * 2 + c["side"][k], device=m.device)
    other = own ^ 1
    selected = torch.as_tensor(
        np.repeat([m.names.index(x) for x in motions], trials), device=m.device
    )
    counter = torch.as_tensor(
        np.array([m.names.index(x) for x in RIVALS])[c["rival"][k]], device=m.device
    )
    offset = torch.as_tensor(c["offset"][k], device=m.device)
    steps = (
        max(
            max(map(len, poses)),
            max(a.repertoire.lens[m.names.index(r)] for r in RIVALS)
            + int(offset.max()),
        )
        + 65
    )
    cmd = torch.zeros_like(m.ids)
    a.safety.zero_()
    stable = torch.ones_like(m.errors)
    peaks = torch.zeros_like(a.q[:, 7:])
    for tick in range(steps):
        if tick % 20 == 0 and stopped():
            raise InterruptedError("Skill search paused")
        cmd.zero_()
        if tick == 0:
            cmd[own] = selected
        cmd[other] = torch.where(offset == tick, counter, 0)
        m.execute(cmd, cmd != 0)
        q = a.q[:, 7:]
        peaks = torch.maximum(
            peaks, torch.maximum(a.bounds[:, 0] - q, q - a.bounds[:, 1])
        )
        if tick >= steps - 25:
            stable &= (
                (a.q[:, 2] > 0.68)
                & ((1 - 2 * a.q[:, 4:6].square().sum(1)) > 0.9781476)
                & (a.v[:, :2].norm(dim=1) < 0.35)
            )
    status = a.check()
    stable &= (
        (a.lane[:, 11] > 0.55) & (a.lane[:, 12] > 0.7) & ~a.lost & ~a.tracker.busy()
    )
    worst = torch.maximum(a.safety[own], a.safety[other])
    # Exact limit counts come from the 500 Hz kernel. Joint names below are
    # diagnostic samples at the policy rate and may miss a short excursion.
    c["joints"] = np.array(
        [
            a.model.joint(a.model.actuator_trnid[j, 0]).name.split("/")[-1]
            for j in range(29)
        ]
    )
    c["limit_50hz"] = (
        torch.stack((peaks[own], peaks[other]), dim=1)
        .cpu()
        .numpy()
        .reshape(len(params), trials, 2, 29)
    )
    c["limit_500hz"] = (
        torch.stack((a.safety[own, 2], a.safety[other, 2]), dim=1)
        .cpu()
        .numpy()
        .reshape(len(params), trials, 2)
    )
    data = torch.stack(
        (
            a.score[own, 0],
            a.score[other, 0],
            a.score[own, 1],
            a.score[other, 1],
            stable[own] & stable[other],
            worst[:, 1],
            worst[:, 2],
            worst[:, 3] / (steps * a.substeps * 29),
            a.lane[own, 2],
        ),
        dim=1,
    )
    results = data.cpu().numpy().reshape(len(params), trials, len(COLUMNS))
    if not np.isfinite(results).all():
        raise FloatingPointError("Nonfinite trial")
    return (
        results,
        c,
        dict(**status, motion_sha256=a.repertoire.digest, adapters=a.punch_hashes),
    )


def summarize(rows):
    hit, taken, given, received, stable, speed, limit, saturation, peak = rows.T
    valid = (stable > 0) & (speed <= 1) & (limit < 0.02) & (saturation < 0.05)
    return {
        "n": len(hit),
        "passed": int(valid.sum()),
        "hits": int(hit.sum()),
        "received": int(taken.sum()),
        "forward_ns": float(given.mean()),
        "received_ns": float(received.mean()),
        "peak_n": float(peak.mean()),
        "recovered": int(stable.sum()),
        "max_speed": float(speed.max()),
        "max_rad": float(limit.max()),
        "max_saturation": float(saturation.max()),
        "flags": int((limit >= 0.02).sum()),
    }


def rank(row):
    # Recovery first, then scoring margin and net signed contact impulse.
    return (
        row["passed"],
        (row["hits"] - row["received"]) / row["n"]
        + 0.1 * (row["forward_ns"] - row["received_ns"]),
    )


def compare(data, seed):
    """Resample entire seat pairs. The confirmation set is fresh for each cycle."""
    metrics = [summarize(d) for d in data]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, data.shape[1] // 2, (4000, data.shape[1] // 2))
    changes = []
    new = metrics[-1]
    passed = new["passed"] == new["n"]
    for old, before in zip(metrics[:-1], data[:-1], strict=True):
        delta = (data[-1, :, 2] - before[:, 2]).reshape(-1, 2).mean(1)
        interval = np.percentile(delta[idx].mean(1), [2.5, 97.5]).tolist()
        changes.append({"delta_ns": float(delta.mean()), "interval95": interval})
        passed &= (
            interval[0] > 0
            and new["hits"] >= old["hits"]
            and new["hits"] - new["received"] >= old["hits"] - old["received"]
            and new["forward_ns"] - new["received_ns"]
            > old["forward_ns"] - old["received_ns"]
        )
    return {"rows": metrics, "changes": changes, "eligible": bool(passed)}


def stopped():
    return (STORE / "STOP").exists() or (ROOT / "STOP").exists()


def evaluate(config, stage, path):
    skill, seed = config["skill"], config["seed"]
    center = config["parent"]
    if stage == "screen":
        params = [
            center,
            *proposals(
                skill,
                config.get("center", center),
                15,
                seed,
                config["scale"],
                support=config.get("support", False),
                pitch=config.get("pitch", False),
            ),
        ]
        trials = 32
    else:
        params = (
            [None, center, config["candidate"]]
            if center
            else [None, config["candidate"]]
        )
        seed += 1
        trials = 192
    data, starts, status = measure(skill, params, trials, seed)
    summary = {"rows": [summarize(x) for x in data]}
    if stage == "screen":
        best = max(range(1, len(params)), key=lambda i: rank(summary["rows"][i]))
        summary["best"] = best
    else:
        summary = compare(data, seed)
        summary["by_rival"] = {
            name: [summarize(x[starts["rival"] == i]) for x in data]
            for i, name in enumerate(RIVALS)
        }
    summary["diagnostics"] = []
    for side in range(2):
        crossed = starts["limit_50hz"][:, :, side] >= 0.02
        summary["diagnostics"].append(
            {
                "robot": "striker" if side == 0 else "opponent",
                "flags_500hz": (starts["limit_500hz"][:, :, side] >= 0.02)
                .sum(1)
                .tolist(),
                "joints_50hz": {
                    str(name): hits.tolist()
                    for name, hits in zip(
                        starts["joints"], crossed.sum(1).T, strict=True
                    )
                    if hits.any()
                },
            }
        )
    np.savez_compressed(
        path.with_suffix(".npz"), metrics=data, columns=COLUMNS, **starts
    )
    atomic_json(
        path,
        dict(
            **status,
            **summary,
            skill=skill,
            version=VERSION,
            params=params,
            seed=seed,
            raw_sha256=hashlib.sha256(
                path.with_suffix(".npz").read_bytes()
            ).hexdigest(),
        ),
    )


def verified_stage(folder, name):
    path = folder / (name + ".json")
    result = json.loads(path.read_text())
    key = "trace_sha256" if name == "admission" else "raw_sha256"
    if result[key] != hashlib.sha256(path.with_suffix(".npz").read_bytes()).hexdigest():
        raise ValueError("Unmatched skill trial data")
    if name in ("screen", "confirm"):
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
            metrics = data["metrics"]
            expected = 32 if name == "screen" else 192
            if (
                metrics.shape != (len(result["params"]), expected, len(COLUMNS))
                or tuple(data["columns"]) != COLUMNS
                or not np.isfinite(metrics).all()
                or result["rows"] != [summarize(x) for x in metrics]
            ):
                raise ValueError("Skill metrics do not match simulation")
            for key, values in cases(result["skill"], expected, result["seed"]).items():
                np.testing.assert_array_equal(values, data[key])
            if (
                name == "confirm"
                and compare(metrics, result["seed"])["eligible"] != result["eligible"]
            ):
                raise ValueError("Invalid skill decision")
    return result


def regressions(skill, report, baseline):
    """Check the changed clip in every combination, as well as overall admission."""
    from .repertoire import COMMANDS, PLANS, admitted

    allowed = admitted(report)
    failed = []
    for i, name in enumerate(COMMANDS):
        old = baseline["groups"][name]
        new = report["groups"][name]
        if i not in allowed or (
            skill in PLANS[i]
            and (
                new["clean"] * old["n"] < old["clean"] * new["n"]
                or new["n"] != old["n"]
            )
        ):
            failed.append(name)
    return failed


def validated_motion(trial, baseline, *, expected_digest=None):
    from .boxing import DATA

    folder = ROOT / f"{trial:06d}"
    bundled = False
    if expected_digest is not None:
        local = folder / "admission.json"
        if (
            not local.exists()
            or json.loads(local.read_text())["motion_sha256"] != expected_digest
        ):
            folder = DATA / "skill_loop" / f"{trial:06d}"
            bundled = True
    screen = verified_stage(folder, "screen")
    result = verified_stage(folder, "confirm")
    # The compact public archive omits the 44 MB pose trace. The arena also
    # verifies the compiled motion digest before training or evaluation.
    report = (
        json.loads((folder / "admission.json").read_text())
        if bundled
        else verified_stage(folder, "admission")
    )
    skill = result["skill"]
    if not (
        result["eligible"]
        and (expected_digest is None or report["motion_sha256"] == expected_digest)
        and result["seed"] == screen["seed"] + 1
        and result["params"][0] is None
        and skill in SKILLS
        and screen["skill"] == skill
        and screen["version"] == result["version"] == VERSION
        and screen["params"][screen["best"]] == result["params"][-1]
        and result["adapters"]
        == baseline["adapters"]
        == report["adapters"]
        == screen["adapters"]
        and report.get("revised")
        and not regressions(skill, report, baseline)
    ):
        raise ValueError("Skill did not pass confirmation and full admission")
    return {skill: trajectories(skill, [result["params"][-1]])[0]}, report


def worker(folder, stage):
    from .combat_check import qualify

    cfg = json.loads((folder / "plan.json").read_text())
    out = folder / (stage + ".json")
    if cfg["version"] != VERSION or cfg["skill"] not in SKILLS:
        raise ValueError("Unexpected search plan")
    if stopped() or out.exists():
        return
    if stage != "screen":
        screen = verified_stage(folder, "screen")
        cfg["candidate"] = screen["params"][screen["best"]]
    if stage == "admission":
        if not verified_stage(folder, "confirm")["eligible"]:
            raise ValueError("Unconfirmed reference")
        skill = cfg["skill"]
        motion = trajectories(skill, [cfg["candidate"]])[0]
        qualify(list(range(33)), 16, out, candidates={skill: motion}, revised=True)
    else:
        evaluate(cfg, stage, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("stage", choices=("screen", "confirm", "admission"))
    args = p.parse_args()
    with gpu():
        worker(args.folder, args.stage)
