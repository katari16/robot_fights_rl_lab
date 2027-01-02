"""Native PufferLib 5 training on live G1 physics. One transition per arena at 50 Hz."""

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from fighter.specialists.train import atomic_json

from . import ACTIONS, CLIPS, SCHEMA, STORE
from .arena import Arena, gpu
from .build import REVISION
from .puffer5 import Trainer
from .reset import Starts
from .task import ROUTES, Match


def permitted():
    data = json.loads((STORE / "validation_500.json").read_text())
    if data["hz"] != 500:
        raise ValueError("Require 500 Hz physical screen")

    def good(i):
        s = data["skills"][CLIPS[i]]
        return (
            s["n"] >= 12
            and s["passed"] == s["n"]
            and (i not in (2, 3, 4) or s["hits"] > 0)
        )

    return [k for k, i in ROUTES.items() if good(i)]


def machine():
    fields = "utilization.gpu,memory.used,memory.free"
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=" + fields,
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    use, used, free = map(int, raw.strip().split(","))
    return {
        "gpu_busy_pct": use,
        "gpu_used_mib": used,
        "gpu_free_mib": free,
        "free_gib": round(shutil.disk_usage(STORE).free / 2**30, 1),
    }


def initial(n, seed):
    rng = np.random.default_rng(seed)
    return (
        rng.uniform(0.55, 1.42, n),
        rng.integers(1, 2**31, n),
        rng.uniform(-0.24, 0.24, n),
    )


def train(args):
    out = args.run
    out.mkdir(exist_ok=True, parents=True)
    n, h = args.worlds, args.horizon
    if args.impact and (not args.combat or args.entry_bonus):
        raise ValueError(
            "--impact requires combat and cannot be combined with entry credit"
        )
    if args.skill_trial and not args.revised:
        raise ValueError("--skill-trial requires --revised and --combat")
    if args.revised and not args.combat:
        raise ValueError("--revised requires --combat")
    if args.close_starts and not args.combat:
        raise ValueError("--close-starts requires --combat")
    if args.combat:
        args.self_play = args.clean = args.fitted = True
    actions = permitted() if not args.self_play else []
    config = {
        "seed": args.seed,
        "worlds": n,
        "horizon": h,
        "epochs": args.epochs,
        "puffer": REVISION,
        "schema": SCHEMA,
        "enabled": actions,
        "physics_hz": 500,
        "policy_hz": 50,
        "reward": "normalized_points_falls_v1",
        "opponent": "approach_v1",
    }
    if args.entry_bonus and not args.clean:
        raise ValueError("--entry-bonus requires --clean")
    if args.fitted and not args.clean:
        raise ValueError("--fitted requires --clean")
    if args.clean and not args.self_play:
        raise ValueError("--clean requires --self-play")
    players = 2 if args.self_play else 1
    if args.self_play:
        from .boxing import (
            ACTIONS_BOX,
            CLEAN,
            FIT,
            FITTED,
            PUNCHES,
            VERSION,
            Boxing,
            EntryBonus,
            checked_arena,
            opening,
        )

        if args.punch or args.range_step:
            raise ValueError(
                "The boxing variant already includes the verified punches and footwork"
            )
        if args.clean:
            config["referee"] = CLEAN
        args.punch = PUNCHES
        args.range_step = True
        config.update(
            enabled=list(ACTIONS_BOX),
            schema=FITTED if args.fitted else VERSION,
            opponent="shared_self_play",
            reward="match_entry_v1" if args.entry_bonus else "match_margin_v1",
            agents=2 * n,
        )
    if args.combat:
        from .repertoire import COMMANDS, Combat, checked_combat
        from .repertoire import VERSION as COMBAT

        if args.close_starts:
            from .repertoire import close_opening

            opening = close_opening
            config["opening"] = "quarter_close_v1"
        if args.impact:
            from .repertoire import impact_margin

            config["reward"] = "match_impact_v1"
        if args.revised:
            config["revised"] = True
        if args.skill_trial:
            config["skill_trial"] = args.skill_trial
        a, enabled = checked_combat(n, revised=args.revised, trial=args.skill_trial)
        config.update(enabled=enabled, schema=COMBAT, motion_sha256=a.repertoire.digest)
    if args.range_step:
        config["footwork"] = "range_step_v1"
    if args.punch:
        from .punches import contract

        config["punch_adapters"] = contract(
            (*args.punch, FIT) if args.fitted else args.punch
        )
    if args.learning_rate != 0.0001:
        config["learning_rate"] = args.learning_rate
    if args.round_ticks != 6000:
        config["round_ticks"] = args.round_ticks
    if (out / "config.json").exists() and json.loads(
        (out / "config.json").read_text()
    ) != config:
        raise ValueError("Use a new run for a changed configuration")
    atomic_json(out / "config.json", config)
    t = Trainer(n * players, h, args.seed, args.epochs, args.learning_rate)
    if args.combat:
        t.actions_registry = COMMANDS
        m = Combat(a, round_ticks=args.round_ticks, enabled=enabled)
    elif args.self_play:
        a = checked_arena(n, config["schema"])
        m = Boxing(a, round_ticks=args.round_ticks, clean=args.clean)
    else:
        a = Arena(n, punches=args.punch, range_step=args.range_step)
        m = Match(a, actions, round_ticks=args.round_ticks)
    files = sorted(out.glob("step_*.npz"))
    if files:
        t.load(files[-1])
    else:
        t.save(out / "step_000000.npz")
    m.start(*(opening if args.self_play else initial)(n, args.seed + t.epoch))
    entry = EntryBonus(a.q[:, :2], a.sides) if args.entry_bonus else None
    pool = Starts(m)
    print("start", config, "resume", t.epoch, machine(), flush=True)
    # Force graph compilation and JIT before starting the timer.
    pool.recycle()
    torch.cuda.synchronize()
    with (out / "progress.jsonl").open("a") as log:
        while t.epoch < args.epochs:
            if (STORE / "STOP").exists() or time.time() >= args.until:
                break
            live = machine()
            if live["free_gib"] < 10 or live["gpu_free_mib"] < 1024:
                raise RuntimeError("Low resources")
            clock = time.monotonic()
            cpu = time.process_time()
            decisions = torch.zeros((h, n * players), device="cuda", dtype=torch.long)
            totals = pool.totals.clone()
            points = torch.zeros(2, device="cuda")
            rew = torch.zeros(1, device="cuda")
            trace = []
            bonus = torch.zeros((), device="cuda") if entry is not None else None
            impact = torch.zeros((), device=m.device) if args.impact else None
            for row in range(h):
                obs, mask, dummy = m.observe()
                # Adjacent GPU lanes are two independent recurrent players in one world.
                seats = slice(None) if args.self_play else slice(None, None, 2)
                act, _ = t.forward(
                    row,
                    obs[seats].contiguous(),
                    m.reward[seats].contiguous(),
                    m.terminal[seats].contiguous(),
                    mask[seats].byte().contiguous(),
                )
                decisions[row] = act
                if args.self_play:
                    m.advance(act, mask)
                    if args.impact:
                        credit = impact_margin(m.delta, a.lane[:, 6])
                        m.reward.add_(credit)
                        impact.add_(credit[::2].abs().sum())
                    if entry is not None:
                        b = entry.step(a.q[:, :2], a.upright(), m.terminal.bool())
                        m.reward.add_(b)
                        bonus.add_(b.sum())
                else:
                    dummy[::2] = act
                    m.advance(dummy, mask)
                points.add_(m.delta.view(n, 2).sum(0))
                rew.add_(m.reward[::2].sum())
                if args.record and t.epoch == 0:
                    trace.append(
                        torch.cat(
                            (a.q[:2].flatten(), a.score[:2, 0], a.tracker.skill[:2])
                        ).clone()
                    )
                pool.recycle()
            safety = a.check()
            if m.errors.any().item() or pool.bad.any().item():
                raise RuntimeError("Invalid state, physics or masked action")
            rollout = time.monotonic() - clock
            metrics = t.update()
            update = time.monotonic() - clock - rollout
            file = out / f"step_{t.epoch:06}.npz"
            t.save(file)
            elapsed = time.monotonic() - clock
            completed = (pool.totals - totals).sum(0).tolist()
            counts = decisions.flatten().bincount(minlength=len(ACTIONS)).tolist()
            probs = np.array(counts[1:], float) / max(1, sum(counts[1:]))
            record = dict(
                epoch=t.epoch,
                steps=t.epoch * n * h * players,
                unix=time.time(),
                wall_s=elapsed,
                rollout_s=rollout,
                update_s=update,
                host_core_pct=100 * (time.process_time() - cpu) / elapsed,
                learner_sps=n * h * players / elapsed,
                physics_world_steps_s=10 * n * h / elapsed,
                aggregate_sim_s_per_s=n * h / 50 / elapsed,
                completed_rounds_h=sum(completed[:3]) * 3600 / elapsed,
                outcome=dict(
                    zip(
                        (
                            "wins",
                            "losses",
                            "draws",
                            "own",
                            "against",
                            "own_losses",
                            "other_losses",
                            "ticks",
                        ),
                        completed,
                        strict=True,
                    )
                ),
                points=points.tolist(),
                reward=rew.item(),
                choices=counts,
                choice_entropy=float(-(probs * np.log(probs.clip(1e-12))).sum()),
                sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                **safety,
                **metrics,
                **machine(),
            )
            if args.impact:
                record["impact_margin_abs"] = impact.item()
            if entry is not None:
                record["range_entries"] = round(bonus.item() / 0.06)
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            atomic_json(out / "latest.json", record)
            print(
                "epoch",
                t.epoch,
                round(record["learner_sps"]),
                "SPS",
                record["points"],
                record["outcome"],
                flush=True,
            )
            if trace:
                arr = torch.stack(trace).cpu().numpy()
                np.savez(
                    out / "random.npz",
                    qpos=arr[:, :72],
                    score=arr[:, 72:74].astype(int),
                    active=np.array(getattr(m, "names", CLIPS))[
                        arr[:, 74:].astype(int)
                    ],
                    fps=[50.0],
                    robot_model="boxing_agile",
                    label="Initial self play"
                    if args.self_play
                    else "Initial random policy vs approach script",
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skill-trial", type=int, help="Admitted local skill search cycle"
    )
    parser.add_argument("--worlds", type=int, default=512)
    parser.add_argument("--horizon", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=419)
    parser.add_argument("--run", type=Path, default=STORE / "baseline")
    parser.add_argument(
        "--combat",
        action="store_true",
        help="Shared self play with the screened 33 command repertoire",
    )
    parser.add_argument(
        "--close-starts",
        action="store_true",
        help="Begin one quarter of combat arenas at knee range",
    )
    parser.add_argument(
        "--revised",
        action="store_true",
        help="Use the screened wider right hook, compact uppercuts and supported left kick",
    )
    parser.add_argument(
        "--impact",
        action="store_true",
        help="Add bounded credit for forward impulse on confirmed scores during training",
    )
    parser.add_argument("--self-play", action="store_true")
    parser.add_argument(
        "--entry-bonus",
        action="store_true",
        help="Credit a single measured approach per round during training",
    )
    parser.add_argument(
        "--fitted",
        action="store_true",
        help="Use the guard-specific right hand correction",
    )
    parser.add_argument(
        "--clean", action="store_true", help="Require 1 N s forward impulse over 100 ms"
    )
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--range-step", action="store_true")
    parser.add_argument("--punch", type=Path, action="append", default=[])
    parser.add_argument("--round-ticks", type=int, default=6000)
    parser.add_argument("--until", type=int, default=2**62)
    args = parser.parse_args()
    with gpu():
        train(args)


if __name__ == "__main__":
    main()
