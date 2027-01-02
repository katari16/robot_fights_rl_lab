# Pivot footwork for the G1

[Watch Pivot in blue win 4–1](experiments/fighter/native5/spacing/pivot.mp4) · [Watch Pivot in red lose 1–3](experiments/fighter/native5/spacing/loss.mp4)

Pivot turns toward the opponent, makes space after an exchange and attacks again. It improved alignment and landed more hits. It also conceded more points against Revised and had more motion warnings. Keep Pursuit 12 as the default.

Both selected videos show the actual scored poses at 50 fps for 12 seconds. The bottom line shows the gap between the pelvises and Pivot's heading error. At 1.72 seconds in both examples, Pivot starts a backward turn. In the win, it moves back 24 cm and returns to attack at 3.70 seconds. It scores at 4.88 seconds. In the loss, it moves back 33 cm but concedes two hits before the step ends.

## What runs

The [public G1 Bot 1 reconstruction](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/native5/native_bot1.cuh) separates approach, settling, attack, recovery and occasional repositioning. The public implementation does not establish production behavior. Our [script](../fighter/planner/spacing.py) uses the same broad sequence with our own discrete G1 motion clips and measured triggers. It has no continuous steering during a committed move.

1. When free, turn toward the rival or advance until a strike is legal. Require less than 0.57 rad of heading error to attack. The existing strike masks can require tighter alignment.
2. Let frozen Pursuit choose among legal strikes. Preserve the reactive guard, motion queue and complete recovery. The selected version uses the recovery built into each clip. The development screen also tested extra settling time.
3. After an attack, consider a backward turn when the gap is below 0.61 m and the heading error is between 0.37 and 0.77 rad. Skip the exit during the first half of a visible opposing strike. This cannot predict an attack that starts on the same tick.
4. Choose the turn direction from the current bearing. Wait for the step to finish, then check range and bearing again. Require another attack before the next retreat.

The new experiment permits backward steps and backward turns at intermediate distances if rear clearance exceeds 0.60 m. It retains existing legal moves, readiness, wall checks and command availability. The frozen control and opponent keep their original masks. These are comparisons of controller packages. All runs used the same motions, weights, motor limits and public G1 scoring. No PPO training or reward shaping ran.

## Fresh comparisons

Each opponent faced five variants on the same 64 openings in both seats. Each row covers 128 bouts. Aligned means the pelvis faced within 20° of the opponent immediately before an attack command. Hits count referee awards for strikes. Flags count bouts with an own travel or speed warning.

| Opponent | Controller | Wins / losses / draws | Points for / against | Hits / strikes | Aligned | Flags |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Impact | Pursuit | 91 / 23 / 14 | 402 / 220 | 267 / 1,051 | 60.9% | 20 |
| Impact | Open retreat | 75 / 32 / 21 | 333 / 172 | 232 / 814 | 66.8% | 26 |
| Impact | Align only | 78 / 27 / 23 | 405 / 239 | 264 / 891 | 76.5% | 37 |
| Impact | Pivot | 89 / 20 / 19 | 426 / 211 | 277 / 755 | 88.7% | 27 |
| Impact | Tight | 78 / 30 / 20 | 400 / 241 | 266 / 836 | 76.1% | 27 |
| Revised | Pursuit | 75 / 18 / 35 | 319 / 181 | 203 / 1,279 | 74.0% | 26 |
| Revised | Open retreat | 60 / 28 / 40 | 298 / 208 | 193 / 1,166 | 76.8% | 21 |
| Revised | Align only | 73 / 23 / 32 | 369 / 227 | 231 / 1,096 | 80.7% | 29 |
| Revised | Pivot | 78 / 17 / 33 | 361 / 229 | 240 / 911 | 93.7% | 30 |
| Revised | Tight | 77 / 18 / 33 | 354 / 208 | 235 / 1,024 | 85.1% | 23 |

Open retreat changes availability alone. Align uses Pivot's approach and attack rules without retreat. Tight retains Pursuit's ordinary choices outside scripted exits, suppresses unscripted retreats and avoids starting an exit late in the bout.

Pivot increased the aligned attack share by 27.8 percentage points against Impact and 19.8 against Revised. The paired 95% intervals were +21.4 to +33.8 and +14.2 to +26.2. It also spent more time within 30° of the opponent, up 7.6 and 8.4 points respectively. Pivot made fewer attacks overall. Its total aligned attack count fell from 1,586 to 1,524.

Count a physical exit when the fighter moves back at least 5 cm along the original line of approach and the gap grows at least 5 cm. Measure until the next command or the bell. Credit only the last retreat before a return attack. A score on return means the fighter gained points during that command.

| Pivot against | Backward turns | Physical exits | Exits without conceding | Return attacks | Scoring returns |
| --- | ---: | ---: | ---: | ---: | ---: |
| Impact | 129 | 118 | 54 | 113 | 34 |
| Revised | 125 | 118 | 73 | 110 | 42 |

A complete backward turn takes 99 control ticks, or 1.98 seconds. Opponents scored during 109 of the 236 physical exits. This exposure remains the main weakness. All variants recorded zero confirmed own falls.

Pivot won 167 of 256 bouts versus 166 for Pursuit. With half credit for draws, the paired match score changed by +0.39 percentage points against Impact and +1.56 against Revised. The respective 95% intervals were −8.20 to +9.38 and −5.86 to +8.59. Both include zero. The intervals use 5,000 resamples of whole opening pairs. Repeat runs can diverge after contact.

[Impact summary](experiments/fighter/native5/spacing/impact.json) · [Impact bouts](experiments/fighter/native5/spacing/impact-bouts.jsonl) · [Revised summary](experiments/fighter/native5/spacing/revised.json) · [Revised bouts](experiments/fighter/native5/spacing/revised-bouts.jsonl) · [Exact video poses](experiments/fighter/native5/spacing/replays.npz)

## Development and reproduction

Three exploratory panels against Impact covered 736 bouts. The [first screen](experiments/fighter/native5/spacing/screen.json) found that frequent exits after two attacks cut wins to 10 of 32 versus 24 for Pursuit. The [timing screen](experiments/fighter/native5/spacing/timing.json) compared exits during recovery with angled retreats. The [third panel](experiments/fighter/native5/spacing/focus.json) tested narrower triggers. We selected Pivot for alignment and return attacks before the two fresh comparisons. The reports record the base revision, working file hashes and final implementation commit. The exploratory code evolved between panels.

Use the environment in the [engineering handoff](g1_handoff.md). The [evaluator](../fighter/planner/eval_spacing.py) saves poses and calls the [movement review](../fighter/planner/spacing_review.py). Run the following commands in the native worktree.

```bash
py=fighter/.venv/bin/python
run=$(mktemp -d fighter/output/planner/spacing.XXXXXXXX)
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/fighter/output/planner/mpl"
"$py" -m fighter.planner.eval_spacing "$run/impact" --seed 2061111 --pairs 64
"$py" -m fighter.planner.eval_spacing "$run/revised" --seed 2061112 --pairs 64 --opponent revised
"$py" -m fighter.planner.spacing_video "$run/impact" "$run/pivot.mp4" --mode pivot --bout 1
```

For a smaller comparison, use `--pairs 4 --modes pursuit pivot` with a fresh seed. The script runs only in the spacing evaluator. The upload arena and the trainer keep their existing behavior.
