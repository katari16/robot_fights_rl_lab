# GigaBrain strike speed

[Watch both G1s exchange punches and kicks](experiments/fighter/native5/velocity/exchange.mp4) · [Compare the original and selected motions](experiments/fighter/native5/velocity/comparison.mp4)

The original right side kick took 0.88 seconds to reach a scoring contact. The new right kick took 0.58 seconds. It landed more often and transferred more forward impulse, even when we counted every trial with excess joint travel as a miss.

GigaBrain controls both simulated robots. The [search](../fighter/planner/velocity.py) changes the [retargeted strike references](g1_strike_tracking.md) while keeping the checkpoint, footwork, delayed AGILE motors and 500 Hz MuJoCo Warp physics fixed. The controller runs at 50 Hz. Both videos play at that same rate.

## Results

The [final evaluation](experiments/fighter/native5/velocity/summary.json) used 216 new attempts per motion. Each pair swapped seats at the same gap, yaw and motor delay seed. Opponents held position, guarded, jabbed or hooked from either side. Each cell shows the original followed by the selected motion.

| Strike | Forward speed at contact, m/s | Impulse per attempt, N·s | Hits | Counters taken | Both robots passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left punch | 0.85 → 1.34 | 2.10 → 3.89 | 85 → 98 | 19 → 16 | 216 → 216 |
| Right punch | 0.82 → 1.36 | 1.75 → 3.38 | 80 → 78 | 15 → 26 | 216 → 216 |
| Right kick | 1.42 → 1.64 | 2.93 → 5.63 | 106 → 148 | 40 → 29 | 191 → 200 |

Only the left punch passed the full comparison against both the existing command and the initial fitted reference. The right punch conceded more counters. The kick recovered every time, but 16 trials exceeded the 0.02 rad joint travel tolerance on at least one robot. With failed trials credited zero, the kick still scored 141 times versus 97 for the original and averaged 5.41 versus 2.63 N·s. The set remains experimental and the default match policy is unchanged.

The [CUDA measurement](../fighter/planner/arena.cu) samples the glove or foot center over the last 2 ms before the first eligible contact. It projects velocity toward the other robot. A kick may score through the shin, so foot speed describes the movement of the leg. The average peak forward foot speed was 3.93 m/s. The table averages contact speeds only over hits. A point requires at least 1 N·s of signed forward impulse in the 100 ms contact window. The impulse column includes misses and failed checks. [Download the paired rows and starts](experiments/fighter/native5/velocity/rows.npz).

## Search diary

1. [Timing and reach](experiments/fighter/native5/velocity/search-1.json). We varied the load, extension and return, then lengthened any segment that would exceed 97% of a joint speed limit. The left punch improved. The support ankle often reached its stop as the kick retracted.
2. [Knee lift and arm windup](experiments/fighter/native5/velocity/search-2.json). The right glove reached 1.98 m/s on hits, but landed 44 times against 56 for the original. We dropped that version.
3. [Support and guard](experiments/fighter/native5/velocity/search-3.json). We moved the support hip and ankle together, pinned the stance foot and varied the free arm. We increased the penalty for counters and failed checks.
4. [Common starts](experiments/fighter/native5/velocity/shortlist.json). Seven candidates per strike faced the same 84 starts. A reflected left punch with the G1 wrist offsets restored won the right arm slot. We froze the [three motions](experiments/fighter/native5/velocity/motions.json) before the final test.

The comparison video shows successful examples near the median impulse against a stationary opponent and against a striking opponent. The original starts from the same conditions. The [continuous exchange](experiments/fighter/native5/velocity/exchange.json) uses scripted commands through the 33 action scheduler. Of 32 simulations, 28 ended upright within the motion limits. In 18 of those, both robots scored and the pair tried all three strikes. The replay shows a bout near the median combined score of those 18. These tests measure simulated skills. They do not establish an RL win rate or hardware readiness.

## Run the demo

Follow the [arena setup](native5.md) and [generate the fitted G1 references](g1_strike_tracking.md#reproduce) first. The replay needs the original motions and GigaBrain weights. It checks the reference and resulting motion hashes.

```bash
py=fighter/.venv/bin/python
out=fighter/output/planner/speed
motions=docs/experiments/fighter/native5/velocity/motions.json
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -m fighter.planner.velocity_demo "$motions" "$out/demo"
"$py" -m fighter.planner.velocity_final "$out/check" --motions "$motions"
"$py" -m fighter.planner.velocity_video "$out/check/final" "$out/video"
```

To repeat the search, run the following in a fresh output directory. Contact outcomes can vary slightly across GPU runs. The saved motions reproduce the selected inputs independently of the search.

```bash
"$py" -m fighter.planner.velocity "$out/first"
"$py" -m fighter.planner.velocity "$out/extended" --seed 47910 --count 18 --trials 24 --extended
"$py" -m fighter.planner.velocity "$out/refined" --seed 28717 --count 14 --trials 36 --rounds 3 --confirm 144 --refine "$out/first/confirm"
"$py" -m fighter.planner.velocity_final "$out/review" --searches "$out/first" "$out/extended" "$out/refined"
```

## Further trials

We varied the reviewed references over three more rounds of 36 starts. Each round kept the current reference and tested nine nearby variations per skill. A variation could advance only if it had no more failed motion checks than its parent. We then compared the finalists with the reviewed references on 216 separate starts per skill, matched across all conditions.

| Skill | Hits | Forward speed at contact, m/s | Impulse per attempt, N·s | Counters | Joint flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left punch | 98 → 100 | 1.29 → 1.28 | 3.87 → 4.07 | 18 → 18 | 0 → 0 |
| Right punch | 80 → 82 | 1.34 → 1.36 | 3.48 → 3.57 | 38 → 35 | 0 → 0 |
| Right kick | 143 → 144 | 1.53 → 1.51 | 4.42 → 4.66 | 29 → 26 | 14 → 12 |

These are small changes. The kick made scoring contact about 20 ms earlier on average, with slightly lower forward speed at contact. Its worst joint excursion increased from 0.043 to 0.047 rad. We kept these candidates in **Practice · Refined strikes** in the [policy arena](g1_policy_arena.md). Ranked matches retain the original registry.

[Watch a practice round](experiments/fighter/native5/challenge/refined.mp4) · [Compare measurements](experiments/fighter/native5/velocity/followup/comparison.json) · [Download paired trials](experiments/fighter/native5/velocity/followup/trials.npz) · [Inspect motion parameters](experiments/fighter/native5/velocity/followup/candidates.json)

To repeat the search after preparing the references, run the following from the repository root.

```bash
fighter/.venv/bin/python -m fighter.planner.velocity_followup \
  docs/experiments/fighter/native5/velocity/motions.json \
  fighter/output/planner/speed_followup --seed 944820
```
