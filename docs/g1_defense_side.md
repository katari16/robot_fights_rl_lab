# G1 defense timing after Pursuit 12

2 January 2027. **Keep Pursuit 12 as the default.** Delaying the left-hand response reduced hits in controlled tests. Full-fight results remain inconclusive.

[Watch a held-out fight, candidate in blue, 3–1](experiments/fighter/native5/defense_side/fight.mp4) · [Watch a held-out loss, candidate in red, 0–1](experiments/fighter/native5/defense_side/failure.mp4) · [Watch a prevented hit and a newly conceded hit](experiments/fighter/native5/defense_side/defense.mp4)

These videos show the actual scored poses at 50 fps and normal speed. The complete fights last 12 seconds. The paired montage lasts 5.7 seconds. Selected clips illustrate behavior. The tables include every completed case.

## Decision and scope

Retain the delayed response as an experimental option. Do not replace the published settings or weights. The controlled gain comes mainly from left jabs. The original left-hook weakness remains partly unresolved.

The experiment changes only the timing of the existing defensive response. It uses Counter 12 weights and the 27 Pursuit settings. It does not train PPO or change the action registry, motions, referee, motor limits, or GigaBrain weights. The training checkpoint remains at update 12.

The candidate waits until the observed opponent phase reaches `0.16` when the left-hand indicator exceeds the right-hand indicator. The original phase limit of `0.46` still applies. These values are fractions of clip duration, not seconds. Right-hand and simultaneous two-hand preparation retain the original response. Detection uses the current observation, never future commands.

The optional API is `Counter(..., defense={"left_start": 0.16})`. The default `defense=None` preserves the old path. Named controls remain separate from the positional settings. The evaluator below calls this API directly. Existing JSON loaders do not load these new named controls.

## Controlled tests

Each attack uses new sampled openings and both seats. Variants share requested starts, actuator delay seeds, and yaw. Neither defender can counterattack. Each probe lasts 95 control ticks after one second of settling.

The development panel tested six variants on 160 cases each. Total hits taken were 70 for stationary, 46 for Pursuit, 59 for cover only, 55 for lean only, 50 for left response off, and 42 for left response delayed. The delayed variant was then frozen. The fresh panel below used 64 cases per attack, 320 cases per variant.

| Incoming attack | Stationary | Pursuit 12 | Delayed left |
| --- | ---: | ---: | ---: |
| Right jab | 26 | 15 | 15 |
| Right hook | 33 | 25 | 25 |
| Left hook | 18 | 24 | 21 |
| Running punch | 9 | 9 | 8 |
| Left jab | 21 | 22 | 9 |
| **Total hits taken** | **107** | **95** | **78** |

The delayed response reduced hits by 5.31 percentage points versus Pursuit. The paired 95% interval is a reduction of 2.50–8.75 points. For left jabs, the reduction was 20.31 points, interval 7.81–34.38. The left-hook interval includes zero. Stationary defense still took fewer left hooks than either reactive variant.

Pursuit had one motion warning in this panel. The delayed response had two. Stationary defense had none. Right-hand results matched exactly in both development and confirmation panels. This supports side isolation on these starts, not a general defense guarantee.

The first two development attempts failed attack-launch validation. One added left-jab start settled beyond the legal 0.72 m range. No failed panel contributes to the reported results. The left-jab opening range became 0.46–0.54 m before the valid development run. Other requested opening ranges remained unchanged. The new preflight check rejects masked requests before simulation.

[Development report](experiments/fighter/native5/defense_side/development-v3.json) · [Fresh controlled report](experiments/fighter/native5/defense_side/defense-holdout.json)

## Full fights

Each opening runs in both seats against a frozen opponent. Every bout below reached 600 control ticks. `Guard off` retains Pursuit offense and joint protection. It disables reactive posture and movement. Its raw report key is `stationary`; the fighter still moves and attacks during full fights.

| Panel | Variant | Wins / losses / draws | Points for / against | Own warnings |
| --- | --- | ---: | ---: | ---: |
| Impact development, 64 bouts each | Pursuit | 43 / 11 / 10 | 222 / 119 | 5 |
| | Delayed left | 50 / 9 / 5 | 209 / 95 | 10 |
| | Guard off | 49 / 9 / 6 | 208 / 86 | 9 |
| Impact holdout, 128 bouts each | Pursuit | 88 / 24 / 16 | 436 / 205 | 26 |
| | Delayed left | 96 / 20 / 12 | 452 / 229 | 19 |
| | Guard off | 93 / 16 / 19 | 447 / 188 | 22 |
| Revised holdout, 128 bouts each | Pursuit | 70 / 19 / 39 | 320 / 159 | 23 |
| | Delayed left | 75 / 16 / 37 | 327 / 156 | 22 |
| | Guard off | 77 / 8 / 43 | 362 / 166 | 23 |

Against Impact on fresh starts, win rate rose from 68.75% to 75.00%. Match score counts draws as half a win. Its paired gain was 4.69 percentage points, 95% interval −3.91 to +13.28. Mean point margin changed by −0.0625, interval −0.5703 to +0.4609. Points conceded rose, despite more wins.

Against Revised, win rate rose from 54.69% to 58.59%. The paired match-score gain was 3.12 points, interval −4.30 to +10.94. Mean margin changed by +0.0781, interval −0.3281 to +0.4844. Revised was excluded from candidate selection.

All intervals use 5,000 bootstrap samples of complete opening pairs. No full-fight interval establishes superiority over Pursuit. Warning changes also vary by panel. These results justify retaining a candidate, not promoting a new default.

[Impact development](experiments/fighter/native5/defense_side/impact-development.json) · [Impact holdout](experiments/fighter/native5/defense_side/impact-holdout.json) · [Revised holdout](experiments/fighter/native5/defense_side/revised-holdout.json)

## Joint diagnostics

The optional `--diagnostics` path records the first and worst excursion of at least 0.02 rad for each robot at 500 Hz. It retains the original running maximum. Each record includes world, seat, joint identity, physical tick, limit side, angle, bounds, current target, delayed target, velocity, torque, effort ratio, clip identity, clip frame, and contact context.

The diagnostic kernel writes only its event buffer. A CUDA test checks that all input buffers remain bit-identical. Defaults do not launch the kernel. Records reset with the arena. They include settling. Physical tick 501 is the first scored substep. The derived control tick subtracts the 500 settling substeps. The raw diagnostic records all simulated substeps; a future early-ended bout needs review at its terminal boundary.

The force fields describe eligible outgoing limb-to-target contacts. They are not all external contact forces. The constraint count covers the world. A clip present during an excursion does not establish its cause.

In the Impact development panel, Pursuit's worst ankle excursion reached 0.05520 rad beyond the lower right-ankle-pitch limit. It occurred at physical tick 3318 during right-side-kick recovery, clip frame 74. The measured angle was −0.92787 rad against a lower limit of −0.87267. The motor applied 35 N·m, its effort cap. The current target was +0.36360 rad and the delayed target was +0.63085 rad. This identifies a saturated recovery event; it does not prove that increasing the reserve will fix it.

The delayed candidate also recorded left-ankle and waist excursions during right-side-kick recovery. No joint or motor limit was relaxed. The next physical experiment should isolate kick recovery and the timing of soft-stop intervention. Keep tactical settings fixed for that comparison.

[Impact development events](experiments/fighter/native5/defense_side/impact-development-joints.json) · [Impact holdout events](experiments/fighter/native5/defense_side/impact-holdout-joints.json) · [Revised events](experiments/fighter/native5/defense_side/revised-holdout-joints.json)

## Repeat variation and validation

A repeated smoke test changed contact outcomes even with diagnostics disabled. Initial pose differences were below 0.00045 in individual qpos coordinates. They grew during contact. A diagnostics-enabled rerun also diverged. These three short runs do not establish trajectory parity or a statistical bound on instrumentation effects. Use saved traces for exact replays.

Both full-fight variants used the same instrumentation setting within each panel. Every recorded worst joint event matched its robot's saved running maximum. Every final score matched its saved trace. The validation covers both robots in all 960 full fights. All 54 referee, controller, interface, defense, and diagnostic tests passed with native GPU checks enabled. Static checks passed.

The completed comparison contains 1,920 controlled probes and 960 full fights. Three small smoke panels and failed launch attempts are excluded. This is inference evaluation, not new policy training. Raw reports, traces, and failed manifests remain in the ignored experiment folder.

[Validation and clip identities](experiments/fighter/native5/defense_side/validation.json) · [Smoke variation](experiments/fighter/native5/defense_side/diagnostic-variation.json) · [Exact fight poses](experiments/fighter/native5/defense_side/fights.npz) · [Exact paired poses](experiments/fighter/native5/defense_side/defense.npz)

## Reproduce

Use the provisioned native worktree and the checks in [the handoff](g1_handoff.md). Check GPU jobs, storage, and STOP markers first. The commands create new outputs and refuse existing directories. Seeds below are now known results. Use different development and holdout seeds for future selection.

```bash
py=fighter/.venv/bin/python
run=$(mktemp -d fighter/output/planner/defense-side.XXXXXXXX)
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/fighter/output/planner/mpl" PYTHONUNBUFFERED=1
"$py" -m fighter.planner.defense_side "$run/development" --seed 9201701 --pairs 16
"$py" -m fighter.planner.defense_side "$run/defense" --seed 9201703 --pairs 32 --modes pursuit left_delay stationary
"$py" -m fighter.planner.defense_side "$run/impact-development" --seed 9201702 --pairs 32 --fight --modes pursuit left_delay stationary --diagnostics
"$py" -m fighter.planner.defense_side "$run/impact" --seed 9201705 --pairs 64 --fight --modes pursuit left_delay stationary --diagnostics
"$py" -m fighter.planner.defense_side "$run/revised" --seed 9201704 --pairs 64 --fight --opponent revised --modes pursuit left_delay stationary --diagnostics
```

The existing evaluator also accepts `--diagnostics`. Its ordinary baseline behavior remains unchanged. The new runner writes manifests, all per-bout rows, grouped intervals, and each variant's poses. Full raw reports retain defense event lists. Portable copies omit those lists and replace machine paths with repository paths.

Run the verified test suite with native checks enabled:

```bash
G1_RULES_GPU=1 G1_NATIVE_TEST=1 G1_BOX_TEST=1 G1_PUNCH_TEST=1 "$py" -m unittest \
  fighter.tests.test_referee fighter.tests.test_joint_events fighter.tests.test_defense_side \
  fighter.tests.test_planner_combat fighter.tests.test_planner_boxing \
  fighter.tests.test_planner fighter.tests.test_challenge \
  fighter.tests.test_planner_skills fighter.tests.test_planner_punches
```

To render the published paired examples again:

```bash
"$py" - <<'PY'
import numpy as np
from pathlib import Path
from fighter.planner.counter_video import probes
from fighter.planner.strike_video import encode
p = Path("docs/experiments/fighter/native5/defense_side")
x = np.load(p / "defense.npz", allow_pickle=False)["trace"]
encode("/tmp/defense-side.mp4", probes(x, [0, 1, 2], seats=[0, 0, 0],
       labels=("Pursuit 12", "Left response delayed")))
PY
```
