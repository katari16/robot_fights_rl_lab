"""Fit and independently screen the right SuperMimic correction from the boxing stance."""

import json

import numpy as np
import torch

from fighter.specialists.train import atomic_json

from . import STORE
from .arena import gpu
from .boxing import CUT, PUNCHES, VERSION, Boxing, checked_arena
from .fit import LIMIT, Adapter
from .punches import contract

FRAMES = 153
SEED = 801552


def tables(actor, population):
    """Use exactly the timing and envelope of Punch plus the boxing guard blend."""
    adapter = Adapter(population, actor, 1, FRAMES)
    start, end = CUT["right_punch"]
    f = torch.arange(start, end, device=actor.q0.device)
    phase = torch.linspace(0, actor.frames - 1, FRAMES, device=f.device).round()[f]
    pulse = adapter.pulses[f]
    frame = (
        (phase + adapter.shift[:, None] * pulse.amax(1))
        .round()
        .long()
        .clamp(0, actor.frames - 1)
    )
    bias = pulse @ adapter.bias
    w = (torch.minimum(f - start, end - 1 - f) / 5).clamp(0, 1)
    blend = actor.q0.new_tensor(population[:, 0:1]) * (w.square() * (3 - 2 * w))
    return frame, bias, blend


def reroute(arena, population, repeats):
    """Use one set of timing and bias tables per group in the same controller."""
    p = next(p for p in arena.punches if p.skill == 3)
    actor = p.actor
    if len(population) * repeats != arena.n or p.length != 50:
        raise ValueError("Check batch and boxing reference")
    frame, bias, blend = tables(actor, population)
    if p.candidates is None or len(p.candidates[1]) != len(population):
        # Candidate zero must reproduce the published right adapter.
        for value, reference in zip(
            (frame, bias, blend), (p.frame, p.bias, p.blend), strict=True
        ):
            torch.testing.assert_close(value[0], reference)
        group = torch.arange(2 * arena.n, device=arena.q.device) // (2 * repeats)
        p.candidates = (group, frame, bias, blend)
        for _ in range(3):
            arena._control()
        torch.cuda.synchronize()
        arena.controller = torch.cuda.CUDAGraph()
        with torch.cuda.graph(arena.controller, stream=torch.cuda.current_stream()):
            arena._control()
    else:
        for dst, source in zip(p.candidates[1:], (frame, bias, blend), strict=True):
            dst.copy_(source)


def measure(arena, population, seed, validation=False):
    repeat = arena.n // len(population)
    reroute(arena, population, repeat)
    m = Boxing(arena, clean=True)
    ids = np.arange(arena.n)
    rng = np.random.default_rng(seed)
    side = ids % 2
    gaps = np.resize([0.52, 0.565, 0.61], repeat)
    yaw = rng.uniform(-0.09, 0.09, repeat)
    if validation:
        gaps = rng.uniform(0.52, 0.62, repeat)
    seeds = rng.integers(1, 2**30, repeat)
    m.start(*(np.resize(x, arena.n) for x in (gaps, seeds, yaw)))
    own = torch.as_tensor(2 * ids + side, device="cuda")
    moves = torch.zeros(arena.n * 2, dtype=torch.long, device="cuda")
    moves[own] = 24
    # In the independent screen half the defenders request active guard.
    if validation:
        moves[own[torch.as_tensor(ids % 4 < 2, device="cuda")] ^ 1] = 32
    arena.safety.zero_()
    stable = []
    for tick in range(120):
        if tick % 40 == 0 and (STORE / "STOP").exists():
            raise InterruptedError("Stopped by user")
        m.advance(moves, m.observe()[1])
        moves.zero_()
        if tick >= 95:
            stable.append(
                (arena.q[:, 2] > 0.68)
                & (arena.v[:, :2].norm(dim=1) < 0.35)
                & (1 - 2 * arena.q[:, 4:6].square().sum(1) > 0.9781476)
            )
    arena.check()
    if m.errors.any():
        raise ValueError("Invalid trial")
    ok = (
        torch.stack(stable).all(0)
        & (arena.lane[:, 11] > 0.55)
        & (arena.lane[:, 12] > 0.7)
        & (arena.safety[:, 1] <= 1)
        & (arena.safety[:, 2] < 0.02)
        & (arena.safety[:, 3] < 120 * 10 * 29 * 0.05)
    )
    measurements = (
        torch.stack(
            [
                arena.score[own, 0],
                arena.score[own, 1],
                arena.lane[own, 2],
                ok[own],
                ok[own ^ 1],
                arena.safety[own, 1],
                arena.safety[own, 2],
            ],
            1,
        )
        .cpu()
        .numpy()
    )
    if not np.isfinite(measurements).all():
        raise ValueError("Invalid physics")
    result = []
    for params, x in zip(
        population, measurements.reshape(len(population), repeat, -1), strict=True
    ):
        failed = int((x[:, 3:5] == 0).any(1).sum())
        result.append(
            {
                "parameters": params.tolist(),
                "n": repeat,
                "passed": repeat - failed,
                "hits": int(x[:, 0].sum()),
                "impulse_ns": float(x[:, 1].mean()),
                "peak_n": float(x[:, 2].mean()),
                "speed_ratio": float(x[:, 5].max()),
                "limit_rad": float(x[:, 6].max()),
                "objective": float(
                    (x[:, 0] + x[:, 1].clip(0, 6) / 6).mean() - 3 * failed
                ),
            }
        )
    return result, measurements


def fit():
    out = STORE / "guard_fit"
    out.mkdir(exist_ok=True, parents=True)
    base = np.array(json.loads(PUNCHES[1].read_text())["groups"][1]["parameters"])
    rng = np.random.default_rng(SEED)
    mean, best, std = base.copy(), base.copy(), LIMIT * 0.58
    a = checked_arena(288)
    for i in range(4):
        pop = rng.normal(mean, std, (24, 10)).clip(-LIMIT, LIMIT)
        pop[:, 0] = pop[:, 0].clip(0.2, 1.0)
        pop[:2] = [base, best]
        rows, _ = measure(a, pop, SEED + 1 + i)
        elite = np.array(
            [r["parameters"] for r in sorted(rows, key=lambda x: -x["objective"])[:5]]
        )
        mean = elite.mean(0)
        std = np.maximum(0.1 * LIMIT, 0.3 * std + 0.7 * elite.std(0))
        best = elite[0]
        atomic_json(out / f"generation_{i}.json", rows)
        print(
            i,
            "base",
            rows[0]["impulse_ns"],
            "best",
            max(rows, key=lambda x: x["objective"]),
            flush=True,
        )
    # Separate distance, bearing, delay and guard combinations from the search.
    # Capture two validation groups, including the original table for parity.
    rows, x = measure(a, np.array([base, best]), SEED + 700, validation=True)
    x = x.reshape(2, -1, 7)
    delta = x[1, :, :2] - x[0, :, :2]
    boot = np.random.default_rng(SEED + 701).integers(0, len(delta), (5000, len(delta)))
    ci = np.quantile(delta[boot].mean(1), [0.025, 0.975], axis=0).T.tolist()
    result = {
        "version": VERSION,
        "adapters": contract(PUNCHES),
        "seed": SEED,
        "groups": rows,
        "interval95": {"clean_hit_rate": ci[0], "impulse_ns": ci[1]},
    }
    np.savez_compressed(out / "validation.npz", metrics=x)
    atomic_json(out / "paired.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    with gpu():
        fit()
