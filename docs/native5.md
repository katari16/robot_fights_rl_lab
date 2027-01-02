# G1 physical training

[Public G1 scoring, pursuit and reactive defense](g1_counter.md) · [Engineering handoff](g1_handoff.md)

[Upload a planner to fight Impact 32](g1_policy_arena.md)

[GigaBrain strike speed and full speed replays](g1_strike_speed.md)

[Retargeted strikes and SuperMimic contact trials](g1_strike_tracking.md)

[Experiment diary](experiments/fighter/native5/index.html) · [Initial rollout](experiments/fighter/native5/random.mp4) · [Previous league](state_league.md) · [Contact specialists](g1_specialists.md)

## Hooks and kicks

[Watch the skill trials](experiments/fighter/native5/combat_skills.mp4) · [Read the physical screen](experiments/fighter/native5/combat_check.json) · [Inspect the paired data](experiments/fighter/native5/paired_hooks.npz)

The original boxing policy could choose nine commands. It could jab from either side, but it had no way to ask for a hook or a kick. The new policy chooses among 33 commands. Both G1s use the same policy with separate observations and memory. This experiment runs entirely in simulation.

### What the policy chose

[Selected round at update 32](experiments/fighter/native5/combat33_mixed_32.mp4) · [Most likely actions](experiments/fighter/native5/combat33_greedy_32.mp4) · [Median sampled round](experiments/fighter/native5/combat33_32.mp4) · [Download the measured policies](https://github.com/katari16/robot_fights_rl_lab/tree/native5-results/combat33)

At [update 4](experiments/fighter/native5/combat33_mixed.mp4), blue used a right side kick. At [update 16](experiments/fighter/native5/combat33_mixed_16.mp4), red opened with a left side kick. By update 32 red opened with hooks from both hands and blue threw a right side kick at 7.8 seconds. These are complete 12 second rounds. We chose the examples for variety, favoring rounds without falls, then a mix of hooks and leg strikes, then scoring by both robots. The two median replays use total points alone.

For each policy we also ran 64 separate bouts against repeated left jabs, right jabs, one two combinations and right side kicks. Each opponent faced both starting sides on eight seeds. A draw counts half in the match score. The preliminary update 4 used only the three punching opponents, so it is excluded here.

| Checkpoint | Selection | Wins | Losses | Draws | Match score |
| --- | --- | ---: | ---: | ---: | ---: |
| [Initial](experiments/fighter/native5/combat33/step_000000.json) | Sampled | 25 | 30 | 9 | 46.1% |
| Initial | Most likely | 22 | 25 | 17 | 47.7% |
| [Update 16](experiments/fighter/native5/combat33/step_000016.json) | Sampled | 22 | 30 | 12 | 43.8% |
| Update 16 | Most likely | 38 | 17 | 9 | 66.4% |
| [Update 32](experiments/fighter/native5/combat33/step_000032.json) | Sampled | 24 | 25 | 15 | 49.2% |
| Update 32 | Most likely | 47 | 11 | 6 | 78.1% |

At update 16 the most likely action was usually a right hook. By update 32 the policy favored a left hook followed by a right jab. It won 15 of 16 bouts against the fixed left jab and 9 of 16 against the right jab. The strongest fixed strategy scored 63.3% on the same panel. With eight seed groups the paired 95% interval for our advantage still spans −3.1 to +34.4 percentage points.

Both robots attacked repeatedly in all 16 sampled mirror bouts at update 32. They started 122 hooks and 11 leg strikes. The most likely choices instead produced 214 hooks and no kicks. Neither mode produced a fall or ring exit. Eight sampled bouts and zero greedy bouts crossed our 0.02 rad joint tolerance. Five first crossings came during uppercuts and three during kicks. Blue's supporting ankle crossed the tolerance in the selected 3 to 3 round. The report records the first crossing during simulation because replaying the commands alone can change contact timing.

### Starting distance

We trained two runs with the same seed, reward, motor delays and evaluation starts. Each collected 4,194,304 player steps. The [standard run](experiments/fighter/native5/combat33/progress.jsonl) used 0.52 to 0.84 m between pelvis centres. In the [second run](experiments/fighter/native5/combat33_close/progress.jsonl), one quarter of arenas started at 0.335 to 0.371 m.

| Starts | Kicks in training | Knees in training | Sampled match score | Most likely match score |
| --- | ---: | ---: | ---: | ---: |
| Standard | 2,668 | 2 | 49.2% | 78.1% |
| [Closer](experiments/fighter/native5/combat33_close/step_000032.json) | 2,348 | 202 | 52.3% | 64.8% |

More time at knee range helped the policy try the knee. At evaluation the closer run still favored a repeated right hook. We kept standard starts for the next run. [Watch the closer run](experiments/fighter/native5/combat33_close_mixed_32.mp4) or [compare its median round](experiments/fighter/native5/combat33_close_32.mp4).

### How much the swing changes contact

The new hooks start with a small dip and a turn away from the target. The waist reverses while the elbow comes around. The other glove stays up. We searched over the timing, waist rotation, shoulder path and elbow angle on each side. GigaBrain tracks the resulting references. The existing SuperMimic corrections still apply to the jabs.

We compared each hook with the jab on the same side. For each of 80 new distance and heading pairs we swapped seats and used the same motor delays across skills. Starts span 0.49 to 0.62 m and ±0.12 radians. All 640 trials finished with both robots stable. Means include misses.

| Motion | Clean hits in 160 | Mean forward impulse | Mean peak force | Mean waist rotation range |
| --- | ---: | ---: | ---: | ---: |
| Left jab | 84 | 2.97 N·s | 105 N | 8.9° |
| Left hook | 86 | 3.67 N·s | 187 N | 50.6° |
| Right jab | 99 | 2.61 N·s | 92 N | 10.2° |
| Right hook | 96 | 2.80 N·s | 168 N | 46.4° |

The [paired comparison](experiments/fighter/native5/paired_hooks.json) gives an average gain of 0.44 N·s across hands, about 16%. Its 95% bootstrap interval runs from 0.28 to 0.62 N·s. On the right alone the interval runs from −0.10 to 0.47 N·s. A high force peak can still be a glancing blow.

### Revised motions

[Watch the revised strikes](experiments/fighter/native5/combat_revised.mp4) · [Inspect all 528 trials](experiments/fighter/native5/combat_revised.json)

We changed four clips after the first two runs. Earlier checkpoints keep their original references. Each training run records a motion digest and rejects a different motion set on evaluation.

* **Right hook.** We tried [40 variations](experiments/fighter/native5/right_refit_41892.json), then tested one on 256 new starts. A wider swing raised clean hits from 141 to 178 and mean peak force from 158 to 192 N. Mean forward impulse rose from 2.51 to 2.66 N·s. The paired 95% interval for that difference spans −0.11 to +0.42 N·s. In the [combination screen](experiments/fighter/native5/right_refit_41892_screen.json), the six punch sequence landed 18 of 96 component strikes versus 19 before. It often lost reach after the second strike.
* **Uppercuts.** Both hands faced incoming jabs and hooks. [Changing wrist targets](experiments/fighter/native5/uppercut_duel.json) left 59 flags in 512 trials. We tried [11 changes in shoulder, elbow and wrist motion](experiments/fighter/native5/uppercut_search.json). On [new starts](experiments/fighter/native5/uppercut_confirm_9.json) the shorter arc cut flags from 59 to zero. Both G1s recovered in all 512 pairs per version. Clean hits went from 109 to 104 and mean impulse from 0.80 to 0.68 N·s.
* **Left side kick.** The original supporting ankle ran close to its limit and sometimes crossed it in repeated screens. A [search over 55 variations](experiments/fighter/native5/support_kick.json) changed the supporting hip, ankle, torso and timing. In the complete screen the worst excursion fell from 0.0193 to 0.014 rad. Both versions scored 13 of 16, with mean impulse falling from 6.43 to 5.69 N·s.

The revised screen admitted all 33 IDs, including 51 scoring contacts across 64 leg strikes. These are controlled starts against a second G1. The training run below uses these motions with the original start distribution.

At [update 4](experiments/fighter/native5/combat33_revised/step_000004.json), the [median sampled fight](experiments/fighter/native5/combat33_revised_4.mp4) included two kicks. Red won 3 to 1. A [selected second bout](experiments/fighter/native5/combat33_revised_mixed_4.mp4) ended 3 to 3. Across 16 sampled mirror bouts the G1s started 100 hooks and 14 leg strikes. Both attacked repeatedly in every round. One front kick crossed the ankle tolerance. Against fixed opponents the sampled policy scored 35.2% and the most likely commands scored 56.3%. The latter still repeated right hooks.

At [update 16](experiments/fighter/native5/combat33_revised/step_000016.json), the revised policy scored 61.7% with the most likely commands versus 66.4% for the original at the same update. Sampled scores were 35.2% versus 43.8%. Two of 16 sampled rounds crossed joint tolerance, compared with five before. One involved a right uppercut and the other a left front kick. Neither robot fell. In a [selected round](experiments/fighter/native5/combat33_revised_mixed_16.mp4), red scored with both kicks, an uppercut and two hooks. Across the 16 sampled rounds we counted 120 hooks and 13 leg strikes. The most likely choices still produced no kicks.

### Training credit for impulse

The referee awards one point once a legal strike transfers at least 1 N·s. The standard reward gives the same credit to any scoring hit. A separate `combat33_impact` run keeps the revised motions, seed, start distribution and referee. It adds 0.015 per N·s above the threshold, capped at 0.075 per scoring strike. We subtract the opponent's credit and pay once, when the 100 ms contact window closes. Misses, repeated contact and unconfirmed hits earn no bonus. We still evaluate wins under the original point rules.

At update 32 the [revised policy](experiments/fighter/native5/combat33_revised/step_000032.json) won 32, lost 22 and drew 10 against the four fixed opponents. With [impulse credit](experiments/fighter/native5/combat33_impact/step_000032.json) it won 38, lost 15 and drew 11. The greedy score rose from 57.8% to 68.0%. The original remained ahead at 78.1%. Impulse given fell from 8.08 to 7.15 N·s per round, while impulse received fell from 7.80 to 6.17 N·s. This reward did not produce stronger average contact.

In sampled self play, one of 16 revised bouts and two of 16 impulse bouts crossed the joint tolerance, versus eight for the original. Neither greedy policy kicked. Compare the [revised round](experiments/fighter/native5/combat33_revised_mixed_32.mp4) with the [impulse round](experiments/fighter/native5/combat33_impact_mixed_32.mp4). Both were selected for variety.

### Repeated skill experiments

[Left hook trials](experiments/fighter/native5/left_hook_4.mp4) · [Selected midpoint bout](experiments/fighter/native5/skill_loop/000004/mixed_16.mp4) · [Recent measurements](https://github.com/katari16/robot_fights_rl_lab/blob/native5-results/skill_review.json)

We changed one motion at a time. Each cycle compared 15 variations and the current motion on 32 starts each. We ranked recovery first, then points and net impulse. We repeated the most promising variation on 96 fresh starts with both seats, matched motor delays, distances and headings. The second G1 held position, guarded, jabbed or hooked with varied timing. A flag means either G1 crossed a joint limit by at least 0.02 radians. Each arrow shows the current motion followed by the candidate.

| Trial | Hits in 192 | Mean impulse given | Joint flags | Decision |
| --- | ---: | ---: | ---: | --- |
| [Left front kick](experiments/fighter/native5/skill_loop/000001/confirm.json) | 58 → 58 | 1.66 → 1.55 N·s | 14 → 17 | Reject |
| [Right hook](experiments/fighter/native5/skill_loop/000002/confirm.json) | 54 → 76 | 1.17 → 1.83 N·s | 0 → 0 | Reject after combinations |
| [Right knee](experiments/fighter/native5/skill_loop/000003/confirm.json) | 24 → 21 | 0.34 → 0.26 N·s | 47 → 51 | Reject |
| [Left hook](experiments/fighter/native5/skill_loop/000004/confirm.json) | 79 → 85 | 2.31 → 2.71 N·s | 0 → 0 | Train separately |
| [Left side kick](experiments/fighter/native5/skill_loop/000005/confirm.json) | 69 → 72 | 1.72 → 1.71 N·s | 36 → 38 | Reject |
| [Right side kick](experiments/fighter/native5/skill_loop/000006/confirm.json) | 88 → 99 | 2.68 → 3.00 N·s | 22 → 20 | Reject |

The right side kick still stressed the supporting ankle. We tried [six changes to knee bend](experiments/fighter/native5/skill_loop/right_pitch/diagnostic.json), keeping the sum of hip, knee and ankle pitch constant. An extra 0.05 radians of bend reduced flags from 11 to 9 in 96 exchanges. On [192 fresh exchanges](experiments/fighter/native5/skill_loop/right_pitch/confirm.json) the original, cycle 6 and deeper bend landed 93, 107 and 109 hits. They recorded 16, 22 and 21 flags. Both G1s recovered every time. The added bend gained 0.07 N·s over cycle 6 with a paired 95% interval from −0.02 to +0.17 N·s. The supporting ankle still rolled too far. Neither change qualified for training.

The [right hook](experiments/fighter/native5/right_hook_2.mp4) looked promising during exchanges. In the [full screen](experiments/fighter/native5/skill_loop/000002/admission.json) it scored eight times from guard versus 12 previously, and the six punch sequence lost two hits. The unchanged right knee also exceeded the joint tolerance in one trial. The [knee diagnostic](experiments/fighter/native5/skill_loop/knee_diagnostic/confirm.json) showed frequent crossings at the supporting ankle and the opponent’s wrist. The [next sweep](experiments/fighter/native5/skill_loop/knee_support/screen.json) shifted roll between the supporting ankle and hip. It selected the same unsuccessful candidate. Repeated contact solves vary slightly.

The longer left hook gained 0.40 N·s on average, including misses. A paired bootstrap over the 96 seat pairs gave a 95% interval of +0.13 to +0.69 N·s. This is a per trial interval in a continuing search. All [33 commands](experiments/fighter/native5/skill_loop/000004/admission.json) passed the physical screen. The double hook landed 21 of 32 component strikes versus 16, and the six punch sequence landed 20 of 96 versus 18. Both examples start from guard. The separate policy run keeps the revised start distribution and reward.

At [update 16](experiments/fighter/native5/skill_loop/000004/step_000016.json), the new policy scored 63.3% greedy and 40.6% sampled against fixed opponents. The previous revised run scored 61.7% and 35.2%. In 16 sampled mirror bouts it started 110 hooks and 11 leg strikes without a joint flag. Its greedy choices still repeated right hooks.

At [update 32](experiments/fighter/native5/skill_loop/000004/step_000032.json) the greedy policy won 29, lost 21 and drew 14. Its 56.3% score fell short of the revised control at 57.8%. Sampling scored 42.2% versus 43.8%. In the 16 greedy mirror bouts it started 467 right hooks and zero leg strikes. The sampled policy used six leg strikes and crossed the joint tolerance in two bouts. We retained the revised control as the search reference. To become the next reference for its skill, a candidate must at least match both control scores and improve one of them.

[Watch the median round](experiments/fighter/native5/skill_loop/000004/sample.mp4) · [Watch the selected round with two leg strikes](experiments/fighter/native5/skill_loop/000004/mixed_32.mp4) · [Download the measured policies](https://github.com/katari16/robot_fights_rl_lab/tree/native5-results/skill_loop/000004)

### Local supervisor

Run after [setup](#reproduce) and [punch actor setup](#reproduce-the-punch-comparisons). The worker rotates through both hooks, three kicks and the right knee. The next local sweep can explore near a rejected motion. Only a confirmed candidate with all 33 commands qualified and no loss of clean hits in the affected combinations can start a separate training run. Old checkpoints keep their exact references.

```bash
tmux new-session -d -s g1-native5-skills -c "$PWD" 'exec bash fighter/planner/run_skills.sh'
cat fighter/output/planner/skill_loop/status.json
```

The scheduler waits five minutes after a cycle. It checks memory and disk space, locks the worker, resumes interrupted stages, bounds worker time and records repeated failures. Training saves each update. The fixed opponent evaluation and a verified replay follow update 32. The most recent twelve cycles appear in `fighter/output/planner/skill_loop/index.html`. Use `touch fighter/output/planner/skill_loop/STOP` to pause. Remove that file to resume. The global planner stop flag takes precedence. A host restart requires launching the scheduler again.

Publishing is opt in. On the personal results checkout, the `PUBLISH_REVIEW` flag in the loop directory enables hourly summaries on the existing `native5-results` branch. The separate chat review can read those summaries when the local filesystem is unavailable. It cannot restart a machine it cannot reach.

### The 33 commands

The IDs follow the published [PufferLib category table](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/g1_semantic_action_table.c) and [motion routes](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/native_motion_routes.c). The [G1 references and scheduler](../fighter/planner/repertoire.py) are independent. Timing, observations, weights and scoring are specific to this simulator. The new checkpoint contract is `rsl.g1.combat33.v1`. Earlier checkpoints keep their original interpretation of slots 18 and 32.

| IDs | Commands in order |
| --- | --- |
| 0, 1 | Continue, neutral |
| 2 to 7 | Forward, backward, strafe left, strafe right, turn left, turn right |
| 8 to 15 | Forward, backward, strafe left and strafe right, each combined first with a left turn and then with a right turn |
| 16 to 19 | Left side kick, left front kick, right side kick, right knee |
| 20 to 24 | Left hook, left jab, double uppercut, right hook, right jab |
| 25 to 28 | Left jab then right uppercut, six punches, run and punch, left then right jab |
| 29 to 32 | Left then right hook, left hook then right jab, double hook, emote |

The planner runs at 50 Hz. Each movement holds a direction for one stride. The planner can renew it at the next boundary. Strikes and combinations lock until recovery. A new component gets its own contact window. At the bell, the queue clears for that arena alone. Distance, direction, wall clearance and current motion restrict the next choice. The approach punch overlaps the swing with a fast step. The double hook goes from a left body hook to a higher left hook.

### What passed in physics

Each command ran 16 times with the attacking seat alternating. The screen checks the exact sequence, movement direction, both robots’ balance, recovery, joint travel, speed and motor saturation. Strike commands must also score at least once across the 16 starts. A full command can pass even when parts of its combination miss. In the six punch sequence just 19 of 96 punches scored. The first two punches accounted for 16 of those points.

| Leg command | Clean hits in 16 | Mean forward impulse | Duration |
| --- | ---: | ---: | ---: |
| Left side kick | 13 | 6.43 N·s | 2.10 s |
| Left front kick | 12 | 5.66 N·s | 2.16 s |
| Right side kick | 12 | 3.53 N·s | 2.08 s |
| Right knee | 13 | 2.14 N·s | 1.96 s |

These starts helped select the leg references. The knee starts closer and the right side kick farther out. The table measures each move in its own range. The video shows selected successful trials with a reset at each cut. The G1s use the same delayed motor model, collision surfaces and torque limits throughout.

At 500 Hz, the scorer integrates signed force toward the opponent for 100 ms from a qualifying contact. One strike can earn one point at 1 N·s. A kick needs the correct shin or foot. The knee needs the right shin within 11 cm of the knee joint. Only contact with a legal target counts. The [CPU and CUDA check](experiments/fighter/native5/combat_contacts.json) covers both seats for the two hooks and four leg moves.

### Reproduce the combat run

Follow [setup](#reproduce) and [download the verified punch actor](#reproduce-the-punch-comparisons) first. The training command uses the recorded screen if there is no local screen. A different motion digest or adapter set stops the run. To generate a fresh screen, its replay and the matched hook comparison, run these commands from the repository root.

```bash
py=fighter/.venv/bin/python
s=fighter/output/planner
export MUJOCO_GL=egl
$py -m fighter.planner.combat_check
$py -m fighter.planner.combat_contacts
$py -m fighter.planner.combat_video
$py -m fighter.planner.motion_search --mode compare --trials 160 --seed 1877154
$py -m fighter.planner.supervise --queue combat33 --until "$(($(date +%s) + 10800))"
$py -m fighter.planner.report
```

To test the revised motions separately, use the same environment and run the following. All search and comparison data stay separate from the original screen.

```bash
$py -m fighter.planner.refine_hook
$py -m fighter.planner.refine_hook --screen "$s/right_refit_41892.json"
$py -m fighter.planner.uppercut_test --mode margin
$py -m fighter.planner.uppercut_test --mode search
$py -m fighter.planner.uppercut_test --mode confirm_9
$py -m fighter.planner.motion_search --mode plant --count 55 --seed 77112 --trials 16 --out support_kick
$py -m fighter.planner.combat_check --revised
$py -m fighter.planner.combat_video --panel "$s/combat_revised.json" --out "$s/combat_revised.mp4" --ids 29 18 23 22 17 16 19 26
$py -m fighter.planner.supervise --queue combat33_revised --until "$(($(date +%s) + 10800))"
```

For the impulse comparison, replace `--queue combat33_revised` with `--queue combat33_impact`. The two queues keep separate checkpoints.

The supervisor saves 32 updates, evaluates updates 0, 16 and 32, and renders a sampled round. The local diary is `fighter/output/planner/index.html`. The [search tool](../fighter/planner/motion_search.py) can compare new references without changing the registered ones. GPU contacts vary slightly between runs. Recheck the admitted IDs before comparing checkpoints.

To replay the revised 5 to 3 round at update 16 from the recorded poses, load the matching exported weights and measurement. The verifier checks the checkpoint digest, both controller identities, score changes and strike starts before rendering.

```bash
ref=1760731612a2fa9cf8b0b3a0c63aa54be28c14a4
mkdir -p "$s/combat_export"
git fetch origin native5-results
for suffix in npz json; do
  git show "$ref:combat33_revised/step_000016.$suffix" > "$s/combat_export/step_000016.$suffix"
done
$py -m fighter.planner.spar_video docs/experiments/fighter/native5/combat33_revised/step_000016.json \
  --mode mixed --checkpoint "$s/combat_export/step_000016.npz" --out "$s/replay16.mp4"
```

## Shared policy boxing

[Watch update 16](experiments/fighter/native5/selfplay_clean_16.mp4) · [Watch update 32](experiments/fighter/native5/selfplay_clean_32.mp4) · [Download the inference checkpoints](https://github.com/katari16/robot_fights_rl_lab/tree/2bb1cf9af5641a69b303beea7f840d0577472b9c/selfplay_clean)

The old front page showed one punch because the test ended after a single skill. The planner also had a timing problem. The original references occupied 2.66 and 3.06 seconds, including long stretches with the arms down. The first scripted benchmark taught the greedy agent to guard and step without attacking.

Both G1s now start in guard, settle for one second and box for 12 seconds. The [scheduler](../fighter/planner/boxing.py) keeps the original timing through extension and retraction, blends back to guard and releases the next decision after 0.90 s on the left or 1.00 s on the right. The policy can choose either hand, a committed left then right combination, footwork or guard. Each hand has to earn its own point. This experiment isolates boxing. Kicks remain in the earlier benchmark.

```mermaid
flowchart TD
    G[Two G1s in one MuJoCo Warp arena] --> R[Red state and legal moves]
    G --> B[Blue state and legal moves]
    R --> P[One PufferLib 5 MinGRU with separate memory per G1]
    B --> P
    P --> S[Independent commands and recovery at 50 Hz]
    S --> W[Frozen GigaBrain control and SuperMimic arm corrections]
    W --> M[Delayed AGILE motors and contacts at 500 Hz]
    M --> G
    M --> F[Referee checks the hand, target and forward impulse]
    F --> L[Native PPO and Muon update from both players]
    L --> P
    P --> E[Frozen policy against itself and three fixed opponents]
```

One training run uses 256 arenas, 512 player observations per tick and 32 updates of 256 ticks. Each robot sees 223 state features from its own position and a mask over 33 possible commands. Nine commands are available in boxing. Both players use the same weights throughout a rollout. Each has a separate recurrent state, action sample and GigaBrain history. The left then right combination is one decision and two recorded punch starts.

The first [touch run](experiments/fighter/native5/selfplay/progress.jsonl) counted an active glove crossing 10 N on a legal body target. In [one round](experiments/fighter/native5/selfplay_4.mp4), a touch scored even though the net forward impulse was negative. We kept that run and changed the referee. The glove must now transfer at least 1 N·s toward the opponent over the full 100 ms after first contact. The rule discards incomplete windows at the bell. It is an experimental scoring choice for simulation.

Each policy receives 0.15 times the change in its point margin, plus 0.6 for a win or minus 0.6 for a loss. A confirmed fall or ring exit takes priority over points. Draws have zero terminal reward. Neither starting a punch nor holding contact earns a point.

### Results against fixed opponents

The [impulse run](experiments/fighter/native5/selfplay_clean/progress.jsonl) finished 3,328 complete rounds, 789 draws and no falls or ring exits. Its 4,194,304 player transitions took 779 measured seconds. Both players contribute training samples, so this corresponds to 2,097,152 arena steps. The number of wins by red against blue only describes the split between seats.

We froze the policy and tested each decision method against a repeated left jab, right jab and combination. Each opponent can turn and approach. The 48 bouts use eight development starts in both seats against all three opponents. Each draw counts as half a win for match score. The last two columns come from 16 separate bouts against the same checkpoint.

| Update | Decision method | Wins | Losses | Draws | Match score | Both threw at least two | Mean punches combined |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [0](experiments/fighter/native5/selfplay_clean/step_000000.json) | Sampled | 22 | 23 | 3 | 49.0% | 16/16 | 11.13 |
| [16](experiments/fighter/native5/selfplay_clean/step_000016.json) | Sampled | 19 | 21 | 8 | 47.9% | 16/16 | 13.63 |
| [32](experiments/fighter/native5/selfplay_clean/step_000032.json) | Sampled | 23 | 17 | 8 | 56.3% | 16/16 | 14.81 |
| 0 | Greedy | 0 | 30 | 18 | 18.8% | 0/16 | 0.00 |
| 16 | Greedy | 23 | 7 | 18 | 66.7% | 6/16 | 7.00 |
| 32 | Greedy | 20 | 5 | 23 | 65.6% | 6/16 | 7.00 |

Sampling already produced exchanges before training. The final sampled policy scored 56.25% against 55.21% for the strongest fixed control. The paired 95% interval for that difference runs from −13.5 to +16.7 percentage points. There is no clear winner yet. Greedy selection performed better against scripts, but two greedy players repeatedly guarded from outside reach in five of eight starting positions.

Each video is one continuous physics trace closest to the median total score for its checkpoint. The first video shows update 16 because both robots scored. Red started 11 punches and blue seven. Their cumulative signed forward impulses were 6.67 and 5.71 N·s. The [action log](experiments/fighter/native5/selfplay_clean/step_000016.npz) counts both hands. The [replay](experiments/fighter/native5/selfplay_clean/step_000016_sample.npz) contains measured poses, points, active skills and impulse at 50 Hz. Update 32 finished 2 to 0 with nine and six punches.

### Right hand and approach

The [first](experiments/fighter/native5/guard1.json) and [second](experiments/fighter/native5/guard2.json) stances blocked every left jab. The [third](experiments/fighter/native5/boxing_check.json) let both hands score. All 48 combinations recovered. Mirroring the [entire left reference](experiments/fighter/native5/boxing_mirror.json) cut mean right impulse from 0.44 to 0.12 N·s in the stationary test. We rejected that variant.

We then [refitted](../fighter/planner/guard_fit.py) the phase and bounded output correction of the existing SuperMimic actor from guard. Four generations of 24 settings used 12 starts each. We compared the selected correction with the original on [144 new paired starts](experiments/fighter/native5/guard_fit.json), varying distance, angle, motor delay and defence. Both versions passed all recovery checks. Clean hits increased from 63 to 76. The paired 95% interval for the increase was 4.9 to 13.9 percentage points. Mean forward impulse changed from 2.19 to 2.23 N·s, with an interval of −0.08 to +0.16 N·s for the change. The improvement in accuracy is clearer than the change in impulse.

The [fixed stance retest](experiments/fighter/native5/boxing_fitted.json) recorded 16 right touches in 48 starts, up from 12, and 0.91 N·s per attempt. It uses three set distances without angle variation. The wider paired screen above is the better estimate for varied starts. The refitted policy and the approach experiment are separate follow ups. Neither change is present in the two videos above.

The approach experiment credits a robot once per round for moving at least 4 cm along its starting line toward its opponent and reaching 0.68 m while upright. Both must start more than 0.72 m apart. This adds 0.06 during training only. The referee, frozen tests and match results stay the same.

### Run a bout

Follow [Reproduce](#reproduce) through the physics checks and [fetch the actor](#reproduce-the-punch-comparisons) through its digest check. The original scripted training and adapter search are optional. To evaluate the saved boxing policy from the repository root, run the following in Bash.

```bash
py=fighter/.venv/bin/python
s=fighter/output/planner
ref=2bb1cf9af5641a69b303beea7f840d0577472b9c
mkdir -p "$s/export"
git fetch origin native5-results
for suffix in npz json; do
  git show "$ref:selfplay_clean/step_000016.$suffix" > "$s/export/step_000016.$suffix"
done
$py -m fighter.planner.box_check
$py -m fighter.planner.spar --out "$s/dev_export" "$s/export/step_000016.npz"
MUJOCO_GL=egl $py -m fighter.planner.spar_video "$s/dev_export/step_000016.json" --out "$s/export.mp4"
```

To replay the exact recorded bout without resimulating, use the saved trace and matching export. A fresh GPU run can vary slightly even with the same opening.

```bash
D=docs/experiments/fighter/native5
MUJOCO_GL=egl $py -m fighter.planner.spar_video "$D/selfplay_clean/step_000016.json" --checkpoint "$s/export/step_000016.npz" --out "$s/recorded.mp4"
```

To train from scratch, the supervisor resumes an existing run, checks resource limits, evaluates updates 0, 16 and 32, then renders a full round. Use a fresh output directory for a fresh experiment. The example uses a three hour local deadline. Create `fighter/output/planner/STOP` to stop the queues.

```bash
export MUJOCO_GL=egl
$py -m fighter.planner.supervise --queue selfplay_clean --until "$(($(date +%s) + 10800))"
$py -m fighter.planner.report
```

The `selfplay` queue uses the original touch rule. The `selfplay_entry` queue changes only the training reward relative to `selfplay_clean`. For `selfplay_fitted`, run `$py -m fighter.planner.box_check --fitted` first. The published correction is checked against the actor reports and the independent trials. To repeat the search without replacing it, run `$py -m fighter.planner.guard_fit`.

## First scripted benchmark

[Initial policy](experiments/fighter/native5/baseline_step_000000.mp4) · [Update 16](experiments/fighter/native5/baseline_step_000016.mp4) · [Configuration](experiments/fighter/native5/baseline.json) · [Training log](experiments/fighter/native5/baseline.jsonl)

The first physical run took 715.3 measured seconds for 4,194,304 transitions, averaging 5,864 learner steps per second. During training the sampled policy won 163 rounds, lost 115 and drew 239. The greedy policy never attempted a strike in either development run. Do not promote it.

| Greedy policy or fixed control | Wins | Losses | Draws | Mean point margin |
| --- | ---: | ---: | ---: | ---: |
| [Initial policy](experiments/fighter/native5/step_000000.json) | 0 | 97 | 31 | −1.10 |
| [After 16 updates](experiments/fighter/native5/step_000016.json) | 0 | 94 | 34 | −1.04 |
| Repeated kick | 3 | 39 | 86 | −0.43 |
| Repeated left jab | 24 | 4 | 100 | +0.22 |
| Repeated right jab | 52 | 1 | 75 | +0.61 |

Each row covers 128 opening windows of 10.24 seconds. Fixed controls come from the update 16 run. Their outcomes varied slightly on repeated Warp runs with the same seeds. The three fewer losses are inconclusive. The trained policy started 160 forward steps and 354 guards. It trailed the right jab by 56.6 percentage points in paired match score, counting draws as half a win. The 95% seed bootstrap interval was −66.0 to −46.1 points. This is a development screen with just 16 independent seed groups.

## Tactical comparisons

Both runs kept the original reward, seed 419 and 4,194,304 samples. The development panel uses the same 128 opening windows. During training the policy samples commands. At evaluation it takes the highest probability legal command.

| Single change | Wins | Losses | Draws | Strike attempts | Replay |
| --- | ---: | ---: | ---: | ---: | --- |
| [10 second rounds](experiments/fighter/native5/short_eval.json) | 0 | 96 | 32 | 0 | [First start](experiments/fighter/native5/short_step_000016.mp4) |
| [Initial learning rate 0.003](experiments/fighter/native5/rate_eval.json) | 3 | 9 | 116 | 143 | [First start](experiments/fighter/native5/rate_step_000016.mp4) |

Short rounds produced more points in sampled training, yet the frozen player still never attacked. With a higher learning rate the player chose guard and right punch. Repeating the right punch won 53 times, lost once and drew 74 times in the same panel. Keep that fixed control in every comparison. The next run gives both players the new punches and keeps the higher learning rate, 120 second clock and original score.

## SuperMimic punches

[Left comparison](experiments/fighter/native5/left_punch.mp4) · [Right comparison](experiments/fighter/native5/right_punch.mp4) · [Search history](experiments/fighter/native5/search.json)

How much momentum does a punch transfer to another simulated G1? The first column in each video uses GigaBrain alone. The second applies a correction to the striking arm. The clips show the first neutral start at 0.60 m. The numbers below include every start, counting a miss as zero.

| Trials | Hits out of 96 | Mean peak force | Mean forward impulse | 95% interval for impulse gain |
| --- | ---: | ---: | ---: | ---: |
| [Left](experiments/fighter/native5/left_punch_trials.json) | 93 → 96 | 136.2 → 158.2 N | 3.015 → 3.789 N·s | +0.713 to +0.839 N·s |
| [Right, mirrored actor](experiments/fighter/native5/right_punch_trials.json) | 80 → 80 | 85.7 → 103.8 N | 2.040 → 2.794 N·s | +0.592 to +0.922 N·s |
| [Right, original actor](experiments/fighter/native5/right_original_trials.json) | 80 → 80 | 85.7 → 94.0 N | 2.072 → 2.095 N·s | −0.007 to +0.055 N·s |

Each pair shared the same initial gap (0.55, 0.60 or 0.65 m), defender command (hold or guard), motor delay draw and starting side. We tested eight fresh delay draws per gap and command in both slots. The mirrored run used its own draws. We resampled the 48 paired seed groups 10,000 times, keeping both sides together. These intervals describe this test grid. Generalization to moving opponents remains open.

The [scorer](../fighter/planner/arena.cu) measures the peak magnitude of the net contact force and integrates its forward component for 100 ms after legal contact. The 0.000020 N in the contact check below measures decoder disagreement. Both adapted punches passed all 96 stability checks per hand. The screen checks height, tilt, joint speed, saturation and position limits, followed by half a second of stable recovery. Motor limits were unchanged. Every right miss occurred against guard at 0.65 m.

We first varied the correction strength for the [left](experiments/fighter/native5/sweep_left_punch.json), [right](experiments/fighter/native5/sweep_right_punch.json) and [kick](experiments/fighter/native5/sweep_right_kick.json). At gain 0.7 the kick transferred 6.16 N·s compared with 4.14 N·s, but two of 24 trials exceeded the joint tolerance and hits fell from 19 to 18. We left this correction disabled.

The [search](../fighter/planner/fit.py) keeps GigaBrain and the trained SuperMimic weights frozen. It fits ten parameters covering blend strength, reference timing and two sets of four joint corrections. Each of four generations compares 16 settings on 12 physical starts. The output stays within the original residual limits. The original right actor showed an inconclusive impulse gain. We reflected the left actor's observations and outputs, then fitted the right hand separately. The [planner](../fighter/planner/punches.py) checks the source digest, recovery, hit count and both confidence intervals before enabling either adapter. This is a simulation experiment.

### Reproduce the punch comparisons

After the environment and motion checks in [Reproduce](#reproduce), fetch the project trained actor. The two selected punches share these weights. The original right and kick trials are historical comparisons with separate actors.

```bash
py=fighter/.venv/bin/python
s=fighter/output/planner
mkdir -p "$s/actors"
curl -fL 'https://raw.githubusercontent.com/katari16/robot_fights_rl_lab/21bb77859969e7d6f3e372730bca8c72f75ddd95/actors/left_punch.npz' -o "$s/actors/left_punch.npz"
echo "a55b287420a2d6de77ef24507459f31715397abe80235ec6057cc7e8feb7f4f8  $s/actors/left_punch.npz" | sha256sum --check
G1_PUNCH_TEST=1 G1_NATIVE_TEST=1 $py -m unittest -v fighter.tests.test_planner fighter.tests.test_planner_punches
$py -m fighter.planner.fit --skills left_punch
MUJOCO_GL=egl $py -m fighter.planner.paired --videos
$py -m fighter.planner.fit --skills right_punch --mirror "$s/fit/left_punch/paired.json" --out "$s/mirrored"
MUJOCO_GL=egl $py -m fighter.planner.paired --root "$s/mirrored" --videos
```

To run the controlled planner experiment directly, the archived actor and the checked in comparison files suffice. The supervisor uses the fitted parameters in [left](experiments/fighter/native5/left_punch.json) and [right](experiments/fighter/native5/right_punch.json). It saves their hashes with the run. A new search may select different parameters on a different GPU.

```bash
$py -m fighter.planner.supervise --queue punches --until "$(date -u -d '+72 hours' +%s)"
```

## Step length and reach

[Watch the comparison](experiments/fighter/native5/approach_repeat.mp4) · [Full step](experiments/fighter/native5/approach.json) · [Short step](experiments/fighter/native5/approach_short.json) · [Repeat with fresh delays](experiments/fighter/native5/approach_repeat.json)

The defender holds position for 99 frames, then starts guarding as the attacker punches. The attacker either waits or steps during those first 99 frames. Both use the fitted punches. The trial includes the transfer back to nominal control. The table shows the right hand, with both sides and eight motor delay draws at each starting distance.

| Starting gap | Stand still, hits | Full step, hits | Full step, passed | Short step, hits | Short step, passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.65 m | 0/16 | 13/16 | 0/16 | 16/16 | 16/16 |
| 0.75 m | 0/16 | 16/16 | 10/16 | 15/16 | 16/16 |
| 0.85 m | 0/16 | 16/16 | 16/16 | 0/16 | 16/16 |
| 0.95 m | 0/16 | 14/16 | 16/16 | 0/16 | 16/16 |

The full step closed too much distance at 0.65 m. It left only 0.33 m between the robots and exceeded the joint tolerance. Scaling forward travel and sagittal leg excursions to 43% kept the same duration and left 0.54 m. In a separate repeat starting at 0.65 m, all 16 right punches landed and passed, with mean forward impulse of 5.05 N·s. The left averaged 5.68 N·s and also landed 16/16. The replay shows the first right punch pair in that repeat. Frame values belong to that single trial.

The next tactical comparison uses the same forward command. It selects a short step when the measured gap is at least 0.64 m and below 0.80 m. Below 0.64 m the forward command is disabled. A longer step remains available from 0.80 m. These thresholds interpolate between tested starts. The controller keeps its choice until the end of the step. The training reward and punch corrections stay fixed. Success against a stationary guard does not establish an advantage in bouts.

```bash
$py -m fighter.planner.approach
$py -m fighter.planner.approach --fraction 0.43 --out "$s/approach_short.json"
MUJOCO_GL=egl $py -m fighter.planner.approach --fraction 0.43 --seed 1791900000 --out "$s/approach_repeat.json" --video "$s/approach_repeat.mp4"
$py -m fighter.planner.supervise --queue footwork --until "$(date -u -d '+72 hours' +%s)"
```

## Source audit

The original worktree and PR 3 retain the CPU MuJoCo league, mjlab reference, older Python PufferLib integration, independent SuperMimic trials, evaluation service and mjswan viewers. The [old state encoder](../fighter/league/arena.py) has 218 inputs. An earlier selector repeated a left punch on every recorded choice. The [impact study](g1_specialists.md) found the reflected left reference improved right punch reach. We reuse this clip, the Kimodo walk segment, official CAD shells, gloves, ring, and mode 15 AGILE parameters. The reference run keeps the specialists disabled.

| Component | Public source inspected | Independent implementation |
| --- | --- | --- |
| Physical experiment | [21 September run](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/native5/validation/observable-balance-physical-training-20260921.md) used 512 arenas, 1,024 robots and a fresh policy. Its 204 wins, 274 losses and 34 draws came from changing weights. | [Training](../fighter/planner/train.py) retains the run budget and scripted opponent structure. A frozen comparison is reported separately. |
| Native learning | [Build](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/native5/build_native.sh) pins 773f923d and adds masking, initial model and temporal credit patches. | [Official 5.0 revision](https://github.com/PufferAI/PufferLib/tree/64e45702080a4fd60873ba0fbd0de6f08a16520b/src) already has masked sampling and PPO, terminal aware recurrent scans and carry snapshots. [Our bridge](../fighter/planner/bridge.cu) uses upstream FP32 initialization, inverse CDF sampling, values, clipped PPO, GAE and Muon. No edits to upstream. Python owns orchestration. |
| Simulator | [Native backend](https://github.com/xinpw8/PufferLib/tree/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/native5/mujoco_gpu) schedules compiled kernels and Newton solves directly. [Runtime](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/native5/runtime.cu) takes ten substeps and samples contact after each. | [Warp](../fighter/planner/arena.py) builds our independent physics graph with implicitfast and elliptic contacts. Torch captures GigaBrain inference separately. Native CUDA computes torque and contact. CUDA events order the learner and physics streams. Device copies move inputs to native rollout storage. |
| Motions | [Commands](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/g1_semantic_action_table.c) distinguish continue, held directions and timed moves. [Routes](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/native_motion_routes.c) rely on existing clips and an external controller. | [Scheduler](../fighter/planner/task.py) runs complete independent references including recovery. Discrete movement steps replace continuous held controls. |
| Opponent | The script approaches above 1.25 m, backs off below 0.72 m, prioritizes heading errors over 0.16 rad, then cycles attacks. It uses the current pose before the learner command. | Same thresholds. Cycle right front kick, left jab and right jab. Invalid requests fall back to neutral if ready, otherwise continue. No self play in this run. |
| Referee | [Normalized reward](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/native5/normalized_reward.h) uses only new points and confirmed own falls. [Round shaping](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/native5/round_reward.h) is separate. | Same reward equation with our independent one point legal contact rule. A fall or ring exit ends our round. No reconstructed countout or controller reset protocol. |
| Competition | [Tournament and human sessions](https://github.com/xinpw8/PufferLib/tree/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/league) separate fixtures, checkpoint hashes, deterministic selection, input and worker sessions. | [Evaluator](../fighter/planner/evaluate.py) freezes weights, swaps sides and pairs controls. Existing human and upload interfaces still use their earlier contracts. |

The fork's [September training branch](https://github.com/xinpw8/PufferLib/tree/73c918b6b443fb79f751c0f3a716da3b8dd750d9) contains earlier solver experiments. The later [T800 source core](https://github.com/xinpw8/PufferLib/tree/9139823a502846f2a616e1fafb6718cee43ce22b) is a separate release. [Trajectory PPO](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/native5/authentic_ppo.cu) reconstructs recorded behavior prefixes. Compact surrogate throughput and the [other training trials](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/TRAINING_LEARNING.md) are excluded from the physical comparison.

The [PufferLib MIT license](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/LICENSE) accompanies the verified source download. The fork also has a root MIT license. We read the fork as a technical reference. Its reports do not provide the production controller weights or permission to redistribute proprietary assets. We use no such material. See [model and actuator sources](g1_physics.md), the [GigaBrain release](https://huggingface.co/open-gigaai/GigaBrain-WBC-0.5) and [motion provenance](../fighter/skills/provenance). The [SuperMimic object work](https://github.com/lamb97/supermimic_humanoid/tree/4a85658c95390ba90b3b9a9564a25352b24199ab) has its own training path.

## Reproduce

Use the repository root, Linux, Python 3.12 and the GPU environment in the fighter lockfile. The build targets the visible GPU and links the CUDA 13 libraries supplied with Torch, NCCL and the host driver. Tested on an RTX PRO 6000 Blackwell Server Edition.

```bash
uv sync --project fighter --extra mjlab --locked
py=fighter/.venv/bin/python
$py -m fighter.download
$py -m fighter.gloves
$py -m fighter.cad
uv pip install --python "$py" --target fighter/output/planner/cuda -r fighter/planner/toolkit.txt
$py -m fighter.planner.build
$py -m fighter.planner.validate --hz 200
$py -m fighter.planner.validate --hz 500
$py -m fighter.planner.contact_check
G1_NATIVE_TEST=1 $py -m unittest -v fighter.tests.test_planner
$py -m fighter.planner.train --record
$py -m fighter.planner.evaluate fighter/output/planner/baseline/step_0000{00,16}.npz --out fighter/output/planner/dev_baseline
MUJOCO_GL=egl $py -m fighter.render fighter/output/planner/baseline/random.npz --output fighter/output/planner/random.mp4
MUJOCO_GL=egl $py -m fighter.planner.report --videos
```

The [build](../fighter/planner/build.py) verifies the upstream digests. The old optional Python PufferLib extra is only needed for historical checkpoints. Training reads the local 500 Hz screen. Revalidate after any change to motions, physics or controller weights. Repeating a training command resumes the latest complete local checkpoint. Parameters, momentum, sampler, counters and recurrent carry are saved. A restarted process uses fresh settled starts and clears recurrent carry through the terminal signal. It does not resume a partly played match. Checkpoint files are trusted local artifacts. Never expose this loader to uploads.

[Archived inference weights](https://github.com/katari16/robot_fights_rl_lab/tree/native5-results/baseline) are paired with the measured report and digests. The [publisher](../fighter/planner/publish.py) verifies the training checkpoint against its evaluation, then exports only inference weights and compatibility metadata to a separate results branch. Use a fresh output directory when evaluating an export.

## Scripted benchmark contract

One learner step is one arena at 50 Hz. The other G1 is scripted. Each 20 ms command advances ten 2 ms substeps. The 200 Hz comparison uses four 5 ms substeps. The policy gains and limits stay fixed. Group delays of 0, 5, 10, 15 and 20 ms become 0, 6, 10, 16 and 20 ms by rounding up. The arms retain zero delay. The 100 ms impulse window spans 50 or 20 substeps respectively.

The [500 Hz motion screen](experiments/fighter/native5/validation_500.json) covered 132 trials with both slots. All 11 motions passed this limited screen. The forward step and right strafe crossed nominal joint limits by up to 0.0119 and 0.0096 rad, below the 0.02 rad simulation tolerance. At [200 Hz](experiments/fighter/native5/validation_200.json), one kick exceeded that tolerance. No hardware limits changed. An independent [device event profile](experiments/fighter/native5/timing_128.json) separates captured steps from eager solver diagnostics. Run it with `$py -m fighter.planner.profile`.

The [contact check](experiments/fighter/native5/contact_check.json) used three strike types and both sides. MuJoCo on CPU decoded the same Warp solver state with `mj_contactForce` and the existing strike code. The maximum absolute difference in any component at first contact was 0.000020 N. Comparing entire trajectories across solvers remains separate.

The [CUDA scorer](../fighter/planner/arena.cu) rotates the elliptic constraint forces into world space, accounts for geometry order, and integrates along the direction toward the defender at first contact. The active hand, or right shin or foot for the kick, must touch the other G1's head, torso or pelvis at 10 N or more. At most one award per strike. The simulator records signed forward impulse in N·s. A point does not imply a strong strike.

The reward is `clip((own new points − opponent new points − own new confirmed fall) / 100, −1, 1)`. No terminal bonus. Loss of height below 0.55 m or upright cosine below 0.7 for 1.5 s confirms a fall. The pelvis leaving ±2.2 m by ±1.5 m ends the bout. Clock expiry uses the score. The GPU restores just the finished worlds to their own settled starting snapshots, including both attention histories and motor state. The tactical RNN sees the terminal flag before the next observation.

## State and actions

The [reference adapter](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/native5/observable_balance.h) reserves 86 columns per fighter. Local offsets 0 to 6 hold root position and quaternion, 7 to 9 heading aligned finite differences, 12 yaw rate, 13 to 41 wrapped hinges, 42 to 70 hinge rates and 71 to 76 heading, tilt, height and availability. The physical report marks joint correspondence unavailable. Opponent columns 86 and 87 instead carry range and bearing divided by π for the angle. Only 172 to 175 carry the actor yaw quaternion in the next block. Slot, phase, duration and time divided by 120, points, referee and history flags, counts and score changes occupy 184, 185, 188 to 191, 202 to 205 and 217 to 218. The adapter excludes other fields and rejects derivatives across gaps longer than 250 ms.

Our version `rsl.g1.privileged.v1` has 223 real inputs. It cannot consume reference checkpoints. Inputs use the acting G1's yaw frame, ordered self then rival, and clip to ±10. Joint and angular velocity axes stay local. Neither policy sees the other player's next action.

| Indices | Values |
| --- | --- |
| 0 to 85 and 86 to 171 | Per G1, arena position XY divided by 2, height, first two local rotation columns, linear speed divided by 3, angular speed divided by 5, 29 angles divided by 3, 29 rates divided by 20, offsets to two gloves and right foot, upright cosine, ready flag, phase and fraction of fall timeout |
| 172 to 183 | Per G1, signed forward, lateral and turn commands and three strike indicators |
| 184 to 201 | Two gloves and right foot velocities per G1, divided by 5 |
| 202 to 210 | Four wall distances divided by 4, relative XY and range divided by 2, both scores divided by 10 |
| 211 to 222 | Paired score changes, decayed impulse, normalized contact ages, falls, guards, then clock fraction and score margin divided by 10 |

The [33 category registry](../fighter/planner/__init__.py) enables 0 continue, 1 neutral, 2 to 7 forward, backward, lateral and turning steps, 18 right front kick, 21 and 24 straight punches, and 32 guard. ID 18 deliberately differs from the reference side kick. ID 32 replaces the emote. Other categories are masked. Neutral locks the next 10 ticks. Continue stays available while a motion is locked through recovery. Report command starts separately from continued execution.

## Parallel simulation throughput

The [seven batch sizes](experiments/fighter/native5/scale.json) use the reference controller and reward. Each run discarded the first update and timed the next two, including PPO and checkpoint writes. GPU load varied while other training jobs ran. The 512 arena reference run above was a separate, longer measurement. Use these figures for planning on this shared machine.

| Arenas | Learner steps/s | Physics steps/s | Simulated seconds/s | PPO seconds/update | Peak sampled GPU memory (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 188 | 1,876 | 3.8 | 0.011 | 26.3 |
| 32 | 616 | 6,164 | 12.3 | 0.007 | 20.4 |
| 64 | 1,000 | 9,997 | 20.0 | 0.021 | 22.3 |
| 128 | 1,802 | 18,016 | 36.0 | 0.023 | 22.9 |
| 256 | 2,461 | 24,605 | 49.2 | 0.069 | 25.8 |
| 512 | 3,386 | 33,859 | 67.7 | 0.136 | 30.0 |
| 1,024 | 5,111 | 51,112 | 102.2 | 0.251 | 30.9 |

Physics steps and simulated time sum across arenas. Memory readings include all processes on the device. Each arena sees just 30.72 simulated seconds across three updates. Only early terminations can finish within that window, so these runs cannot estimate the sustained rate of completed 120 second bouts.

## Experiment management

The physical run uses two 256 wide MinGRU layers, 512 arenas, 512 ticks per update, minibatches of 8,192, replay ratio 1, initial learning rate 0.0001 with cosine decay, entropy 0.001, gamma 0.9998844821426083, lambda 0.9978673240629938 and seed 419. Sixteen updates yield 4,194,304 transitions. The 6,161.35 SPS published on Spark includes PPO and checkpoint writes. Our clock includes rollout, training and checkpoint writes. It excludes compilation, initial settling, rendering and external monitoring. GPU utilization and memory are machine wide. The GPUs, contact geometry, action masks, controller and referee differ.

The default queue runs the reference, paired development, a 500 tick round ablation and a batch size sweep. The independent `--queue rate` queue runs the learning rate comparison. The first rollout at each batch size is warmup. The supervisor uses a file lock, bounds retries and checks resources. It never replaces unrelated jobs. Inspect `fighter/output/planner/supervisor.json`, `baseline/progress.jsonl` and `index.html`. Touch `fighter/output/planner/STOP` to stop. On a fresh machine, run the queue after validation with an explicit Unix deadline.

```bash
fighter/.venv/bin/python -m fighter.planner.supervise --until "$(date -u -d '+72 hours' +%s)"
```

The development panel groups both starting sides and four opponents by seed. The confidence interval resamples complete seed groups. Treat short windows as diagnostics. Reserve separate full matches, unseen opponents and independent seeds for promotion. The initial evaluation does not support promoting any policy.
