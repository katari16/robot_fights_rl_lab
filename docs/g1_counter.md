# G1 scoring and reactive defense

[Watch Pursuit 12 fight Impact 32](experiments/fighter/native5/counter/pursuit.mp4) · [Watch self play](experiments/fighter/native5/counter/mirror.mp4) · [Compare defensive reactions](experiments/fighter/native5/counter/evasion.mp4)

The red G1 closes with a running punch, throws hooks at close range and kicks when the blue G1 makes space. It wins the selected bout 8 to 2. Both robots stayed inside the joint and speed tolerances. The replay shows all 12 seconds at 50 frames per second.

## What changed

We compiled the [public G1 hit detector, fall detector and referee](https://github.com/xinpw8/PufferLib/tree/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1) into the MuJoCo Warp loop. The [build](../fighter/planner/build_referee.py) pins each source by SHA256. Our [adapter](../fighter/planner/referee.cu) supplies contact entries every 2 ms, plus body velocities, floor contacts and the intended limb and timing of each local strike. Sustained contact cannot repeatedly earn points.

A qualifying punch earns 1 point and a kick earns 2. Clearing a slip count awards the opponent 3. A knockout awards 5. The [PPO reward](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/native5/normalized_reward.h) subtracts points conceded and one point per newly confirmed own fall from points earned, divides by 100 and clips to the range from −1 to 1. There is no extra win bonus.

These tests use our own two mode 15 G1s, GigaBrain tracker, delayed AGILE motors, motions and 33 commands. We measure one segment up to 12 seconds, ending early on a reset or round boundary. There is no get-up controller here. The knockout test uses a synthetic fall. The recorded fights did not exercise slip recovery or a full 120 second round. The [upload arena](g1_policy_arena.md) still uses its original scoring so earlier rankings stay comparable.

## Training

We initialized a recurrent PufferLib 5 planner from Impact 32 and trained against a frozen copy for [786,432 decisions](experiments/fighter/native5/counter/progress.jsonl). Greedy PPO still skipped kicks. We then [searched](../fighter/planner/search_counter.py) 96 tactical settings over 2,304 development bouts and compared [16 guard settings](experiments/fighter/native5/counter/selection.json). The search also valued initiative, balance and joint travel. It left the PPO reward unchanged.

The [planner](../fighter/planner/tactics.py) uses the opponent's current arm, movement phase and range. The guard raises the arms and leans away during windup. A bounded waist correction goes through the motors. Both players choose from the same pre-action state. The tactical settings and the [trained weights](../fighter/checkpoints/challenge/counter12.npz) are both required.

[Counter 12](experiments/fighter/native5/counter/counter.mp4) won [94 of 128](experiments/fighter/native5/counter/impact.json) against Impact 32 and [48 of 64](experiments/fighter/native5/counter/revised.json) against Revised 32. It sometimes turned or gestured after making space. Two follow-up settings won [64 of 96](experiments/fighter/native5/counter/pressure_check.json) and [53 of 96](experiments/fighter/native5/counter/inside_check.json) on separate starts. We kept testing how to re-enter range.

[Pursuit 12](../fighter/checkpoints/challenge/pursuit12.json) favors closing at distance, running punches when lined up and a strike over a turn at close range. It also starts protecting joint travel earlier. We chose candidate 12 from a [16 candidate screen](experiments/fighter/native5/counter/pursuit.json) before the comparison below.

## Results

We drew 64 fresh openings with gaps from 0.37 to 0.91 m, varied yaw and motor delay, and swapped sides for each opening. Each row faced the same frozen Impact 32 after one second of settling. Wins, losses and draws use the score at the end of the segment.

| Planner | Wins | Losses | Draws | Points for and against | Attempts | Landed | Kicks landed | Joint warnings |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Impact 32 | 42 | 31 | 55 | 140 to 117 | 1,510 | 140 | 0 | 4 |
| PPO alone | 58 | 32 | 38 | 198 to 142 | 1,587 | 198 | 0 | 3 |
| Counter 12 | 95 | 21 | 12 | 453 to 212 | 908 | 295 | 158 | 43 |
| Pursuit 12 without reactive guard | 95 | 17 | 16 | 423 to 175 | 967 | 273 | 150 | 17 |
| Pursuit 12 | 98 | 16 | 14 | 492 to 204 | 988 | 321 | 171 | 23 |

[Per-bout results and paired intervals](experiments/fighter/native5/counter/pursuit_check.json) use `counter` for the tested candidate and `prior` for Counter 12. Pursuit 12 gained 2.07 points of margin per bout over Impact 32. The 95% interval was 1.63 to 2.51 from 5,000 bootstrap samples grouped by opening. It threw fewer strikes than Impact 32 but landed over twice as many. Against the previous Counter 12 configuration, running punch attempts rose from 59 to 116 and gestures fell from 8 to zero. The difference in win rate between the two new configurations remains uncertain.

**Simulation only.** The 0.02 rad joint travel threshold was crossed in 23 of 128 bouts by Pursuit 12. Both fighters stayed inside travel and speed tolerances in 104 bouts. Pursuit won 78 of those, lost 15 and drew 11. All bouts count in the main table.

On 32 more paired starts against [Revised 32](experiments/fighter/native5/counter/pursuit_revised.json), Pursuit 12 and Counter 12 each won 36, lost 11 and drew 17. Pursuit threw 676 strikes to Counter's 509, landed 106 to Counter's 116 and triggered 5 joint warnings to Counter's 15. In [64 self play bouts](experiments/fighter/native5/counter/pursuit_mirror.json), both G1s ran the same controller with separate memory. They landed 70 kicks between them and drew 28 times.

## Defense

The [controlled test](experiments/fighter/native5/counter/pursuit_defense.json) repeated 256 attacks against a stationary guard and a reactive guard with counterattacks disabled. Hits taken fell from 97 to 74. The paired 95% interval for the reduction was 1.6 to 16.4 percentage points.

| Incoming attack | Stationary guard | Reactive guard |
| --- | ---: | ---: |
| Right jab | 30 | 14 |
| Right hook | 40 | 21 |
| Left hook | 10 | 21 |
| Running punch | 17 | 18 |

The [comparison](experiments/fighter/native5/counter/evasion.mp4) shows two successes followed by a left hook that the reaction made worse. Forty paired cases changed from a hit to a miss while the guard was active and the head moved back or sideways at least 6 cm for three consecutive samples. The test measures the combined effect of covering and moving. In live fights the guard increased both points earned and points conceded. The win difference versus disabling it was inconclusive.

## Reproduce

Use the repository root. Follow the [native Linux and CUDA setup](native5.md#reproduce) through the build and [fetch the punch actor](native5.md#reproduce-the-punch-comparisons) through its digest check. The normal evaluation uses the registered revised strikes. There is no need to train another motion tracker.

```bash
py=fighter/.venv/bin/python
s=fighter/output/planner
cfg=fighter/checkpoints/challenge/pursuit12.json
out=docs/experiments/fighter/native5/counter
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ref=5526fd2aecfd08c97da889dcd326ffd4e9603cb2
git fetch origin native5-results
git show "$ref:combat33_impact/step_000032.npz" > "$s/impact32_export.npz"
git show "$ref:combat33_revised/step_000032.npz" > "$s/revised32_export.npz"
"$py" -m fighter.planner.build_referee
G1_RULES_GPU=1 "$py" -m unittest fighter.tests.test_referee
"$py" -m fighter.planner.eval_counter "$s/new_impact" --params "$cfg" --seed 5714621
"$py" -m fighter.planner.eval_counter "$s/new_revised" --params "$cfg" --opponent revised --pairs 32 --seed 7235643
"$py" -m fighter.planner.defense_probe "$s/new_defense" --params "$cfg" --seed 618154
"$py" -m fighter.planner.counter_selfplay "$s/new_mirror" --params "$cfg" --seed 8538741
"$py" -m fighter.planner.counter_video "$s/new_impact" "$s/new_fight.mp4" --bout 10
```

Choose new output folders for each evaluation. The report includes both seat assignments and the individual scores. GPU contacts can vary on a rerun. To replay the recorded poses, use [the archived traces](experiments/fighter/native5/counter/replays.npz) with the same model assets.

```bash
for clip in pursuit mirror evasion counter selfplay defense; do
  "$py" -m fighter.planner.counter_video "$out" "$s/$clip.mp4" --published "$clip"
done
```

The two Pursuit bouts are indices 10 and 40. The defensive probes are 10, 108 and 170. The earlier Counter examples are [bout 70](experiments/fighter/native5/counter/counter.mp4), [mirror 55](experiments/fighter/native5/counter/selfplay.mp4) and [probes 14, 102 and 188](experiments/fighter/native5/counter/defense.mp4). All indices start at zero. These are selected examples. The tables include every bout.

To repeat PPO and the development search, run the following separately. The final pressure screen uses the published Counter checkpoint and parameters as its starting point. For an independent retraining run, select again on development starts before testing on new seeds.

```bash
"$py" -m fighter.planner.train_referee "$s/new_policy"
ckpt="$s/new_policy/step_000012.npz"
"$py" -m fighter.planner.search_counter "$s/new_search" --checkpoint "$ckpt"
"$py" -m fighter.planner.select_counter "$s/new_search" "$s/new_selection.json" --checkpoint "$ckpt"
"$py" -m fighter.planner.pressure "$s/new_pursuit.json" --pursuit
```
