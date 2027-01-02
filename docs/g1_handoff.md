# G1 fighter engineering handoff

[Pivot footwork](g1_spacing.md) adds an experimental script for facing, retreat and re-entry. It improved attack alignment in fresh comparisons. Match wins remained close, and motion warnings increased. The default remains Pursuit 12.

**Continuation, 2 January 2027:** [Hand-specific defense experiments](g1_defense_side.md) add 1,920 controlled probes, 960 full fights, and 500 Hz joint diagnostics. Delayed left-hand response improved controlled defense. Full-fight superiority remains unproven. Keep Pursuit 12 as the default.

Snapshot on 2 January 2027. The measured code and results are at [ac10f4ca](https://github.com/katari16/robot_fights_rl_lab/commit/ac10f4cab2404faea64ad06071b27877774a8d0a). Newer work may exist. Verify the branch, workers and local output before starting a job.

[Watch the latest fight](experiments/fighter/native5/counter/pursuit.mp4) · [Watch self play](experiments/fighter/native5/counter/mirror.mp4) · [Watch two defensive successes and a failure](experiments/fighter/native5/counter/evasion.mp4) · [Read the experiment report](g1_counter.md)

## Start here

The European Robot Fighting League needs a physically simulated Unitree G1 fighter that can close distance, strike in combinations, defend, recover and play against people or submitted policies. The immediate job is to improve the fighter in simulation. Keep the low level controller and motion library fixed while comparing tactics. Test motion changes independently, then repeat the tactical evaluation.

**Start with Pursuit 12.** It runs the trained [Counter weights](../fighter/checkpoints/challenge/counter12.npz) with [Pursuit settings](../fighter/checkpoints/challenge/pursuit12.json), the [tactical controller](../fighter/planner/tactics.py) and the [public G1 referee integration](../fighter/planner/referee.py). There is no separate `pursuit12.npz`. Using the weights alone gives the PPO comparison. Omitting `--params` in the matching evaluation commands gives Counter 12.

**The first experiment should target left hooks.** In 64 controlled left hook tests, the reactive defense took 21 hits and the stationary guard took 10. Replay probe 170. Test a reduced or delayed response to that side alongside the current behavior, using new development openings. Keep the strong right hand defense as a control. Check actual fights, including failures, before adopting the change.

**The second problem is joint travel.** In 128 fights against Impact 32, Pursuit crossed the 0.02 rad threshold 23 times. Look at bout 50, tick 523. The left ankle pitch reached about −0.92342 rad against a lower limit of −0.87267. Preserve the motor limits and add joint identity to the 500 Hz diagnostics before changing the motion.

**The third problem is a narrow repertoire.** Of 988 strikes on that panel, 623 were right hooks, 249 were right side kicks and 116 were running punches. A high score can hide a repeated tactic. Expand the opponent pool and test follow-up decisions before claiming general fighting ability.

### Navigation

1. [Repository and ownership](#repository-and-ownership)
2. [First run on an existing machine](#first-run-on-an-existing-machine)
3. [Fresh installation](#fresh-installation)
4. [What the results establish](#what-the-results-establish)
5. [How a fight runs](#how-a-fight-runs)
6. [Referee and scoring](#referee-and-scoring)
7. [Training, search and checkpoints](#training-search-and-checkpoints)
8. [Evaluation and replay](#evaluation-and-replay)
9. [Motion tracking and physical contact](#motion-tracking-and-physical-contact)
10. [Workers and scheduled reviews](#workers-and-scheduled-reviews)
11. [Viewers, submissions and human play](#viewers-submissions-and-human-play)
12. [Next experiments](#next-experiments)
13. [Tests and delivery](#tests-and-delivery)

## Repository and ownership

| Item | Location or status at the snapshot |
| --- | --- |
| Canonical repository | [katari16/robot_fights_rl_lab](https://github.com/katari16/robot_fights_rl_lab), personal account only |
| Active development branch | [feat/g1-native5](https://github.com/katari16/robot_fights_rl_lab/tree/feat/g1-native5), [PR 4](https://github.com/katari16/robot_fights_rl_lab/pull/4) |
| Base of PR 4 | [feat/g1-skill-fighter](https://github.com/katari16/robot_fights_rl_lab/tree/feat/g1-skill-fighter) at `cab9b595`, [PR 3](https://github.com/katari16/robot_fights_rl_lab/pull/3) into `main`. Both PRs were open. |
| Earlier work | [Arena](simulation.md), [training guide](README.md), [policy history](native5.md), [HTML diary](experiments/fighter/native5/index.html) |
| Results refs | [native5-results](https://github.com/katari16/robot_fights_rl_lab/tree/native5-results), [specialist-results](https://github.com/katari16/robot_fights_rl_lab/tree/specialist-results), [state-league-results](https://github.com/katari16/robot_fights_rl_lab/tree/state-league-results) |
| Recent commits | `5bc41931` integrates the referee, `d8836355` adds training, tactics and tests, `ac10f4ca` publishes reports and replays |
| Older foundations | `8d4785d1`, `6e3f74e4` and `212c23de` cover the upload arena. `7f92f6b5` covers retargeted contact specialists. `c56c4859` covers revised practice motions. |

Keep work in the existing personal repository. No organization, force push, branch replacement, destructive cleanup, paid compute, public service deployment or physical robot operation. The repository is public. Keep credentials, private submissions, system details, caches and raw training outputs out of commits. Use the existing GitHub identity and meaningful feature commits without automated coauthor trailers. Inspect both worktrees before changing shared code or environments. The PRs are stacked, so a diff against main can include the entire earlier project.

The [external source inventory](repositories.md) records origin tags and revisions. These are tracked directories. In the native worktree only a subset is materialized by sparse checkout. Use `git ls-tree HEAD external/`, `git sparse-checkout list` and `git show HEAD:external/kimodo/UPSTREAM.json` before assuming code disappeared. A complete clone also includes other tools such as GR00T, Kimodo, ProtoMotions, UMR, FlowHMR, GVHMR, Unitree SDK2, the two Unitree RL labs and SuperMimic. Check licenses and data permissions separately. Keep the RSL arena independent of proprietary game binaries, services, controllers and art.

## First run on an existing machine

Run from the root of the native worktree in Bash. Commands below share these shell variables. On a shared machine, check live jobs, locks, storage and GPU load first. Inspect existing output before starting anything expensive.

```bash
git status --short --branch
git worktree list
git log -5 --oneline
git remote -v
git sparse-checkout list
tmux list-sessions
nvidia-smi
df -h .
py=fighter/.venv/bin/python
s=fighter/output/planner
d=fighter/output/specialist
cfg=fighter/checkpoints/challenge/pursuit12.json
out=docs/experiments/fighter/native5/counter
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/$s/mpl" PYTHONUNBUFFERED=1
ls -ld fighter/.venv fighter/models "$s/cuda" "$d/upstream"
ls -lh "$s"/{puffer5.so,referee.cubin,impact32_export.npz,revised32_export.npz,actors/left_punch.npz}
cat "$s/skill_loop/status.json" "$s/skill_loop/published.json"
find fighter/output -maxdepth 3 -name STOP -print
```

If the dependencies and assets exist, verify them before reinstalling anything. The following short test ran successfully while preparing this handoff. It uses two starts, two seats and five variants, with five seconds of scored simulation per bout. It checks the pipeline. Exclude these starts from later claims.

```bash
run=$(mktemp -d "$s/handoff-check.XXXXXXXX")
G1_RULES_GPU=1 "$py" -m unittest fighter.tests.test_referee
"$py" -m fighter.planner.eval_counter "$run/smoke" --params "$cfg" --pairs 2 --steps 250 --seed 4726199
"$py" -m fighter.planner.counter_video "$run/smoke" "$run/smoke.mp4" --bout 0
printf 'Run directory %s\n' "$run"
```

The expected outputs include `smoke/report.json`, `smoke/counter.npz` and a 250 frame H.264 replay. Check the first terminal tick if a bout ends early. For a minimal replay without simulating again, use the archived poses and installed model assets.

```bash
"$py" -m fighter.planner.counter_video "$out" "$run/pursuit.mp4" --published pursuit
```

## Fresh installation

Use a separate clean checkout if the existing environments are shared. The tested host had an RTX PRO 6000 Blackwell Server Edition, Python 3.12.16, Torch 2.15.0, MuJoCo and MuJoCo Warp 3.5.0, Warp 1.12.0, NumPy 1.26.4 and mjlab 1.2.0. Prefer the [fighter lockfile](../fighter/uv.lock). CUDA 13, the driver, NCCL, a working compiler, EGL and the pinned toolkit matter. The native builder targets the visible GPU. Rebuild the local shared library and cubin on a different architecture.

```bash
git clone --branch feat/g1-native5 https://github.com/katari16/robot_fights_rl_lab.git
cd robot_fights_rl_lab
py=fighter/.venv/bin/python
s=fighter/output/planner
mkdir -p "$s/actors"
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/$s/mpl" PYTHONUNBUFFERED=1
uv sync --project fighter --extra mjlab --locked
"$py" -m fighter.download
"$py" -m fighter.gloves
"$py" -m fighter.cad
uv pip install --python "$py" --target "$s/cuda" -r fighter/planner/toolkit.txt
"$py" -m fighter.planner.build
"$py" -m fighter.planner.build_referee
curl -fL 'https://raw.githubusercontent.com/katari16/robot_fights_rl_lab/21bb77859969e7d6f3e372730bca8c72f75ddd95/actors/left_punch.npz' -o "$s/actors/left_punch.npz"
echo "a55b287420a2d6de77ef24507459f31715397abe80235ec6057cc7e8feb7f4f8  $s/actors/left_punch.npz" | sha256sum --check
ref=5526fd2aecfd08c97da889dcd326ffd4e9603cb2
git fetch origin native5-results
git show "$ref:combat33_impact/step_000032.npz" > "$s/impact32_export.npz"
git show "$ref:combat33_revised/step_000032.npz" > "$s/revised32_export.npz"
echo "6d0547d9ccadfa3c9b5e26137eada39c072f7a2222c8d2cdfcad9a8438ee9bae  $s/impact32_export.npz" | sha256sum --check
echo "2d7d29c16f63aa7194cc2889e3803b11702d7b2ae8e573811a648fa1412ff81e  $s/revised32_export.npz" | sha256sum --check
```

Re-enter the first run section after installation. These are the setup steps assembled from the project guides. The handoff verification used the provisioned environment. A clean machine install was not repeated. For the browser interfaces also use `uv sync --project simulation --locked` and install the Linux seccomp runtime. For object specialists use a separate upstream environment. [Setup and source audit](native5.md#reproduce) · [Punch actor](native5.md#reproduce-the-punch-comparisons) · [Specialist setup](g1_specialists.md) · [Fitted references](g1_strike_tracking.md#reproduce)

## What the results establish

The [latest complete results](experiments/fighter/native5/counter/pursuit_check.json) come from 64 openings, each run twice with seats swapped. Gaps ranged from 0.37 to 0.91 m. Initial yaw was sampled within ±0.15 rad and actuator delay seeds were paired. The same frozen Impact 32 opposed every variant. Each segment had one second to settle followed by up to 12 seconds of scoring. These bouts all ran 600 control ticks.

| Variant in report | Wins | Losses | Draws | Points for / against | Strike starts | Scored hits | Scored kicks | Own flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `impact` · Impact 32 | 42 | 31 | 55 | 140 / 117 | 1,510 | 140 | 0 | 4 |
| `ppo` · trained weights alone | 58 | 32 | 38 | 198 / 142 | 1,587 | 198 | 0 | 3 |
| `prior` · Counter 12 | 95 | 21 | 12 | 453 / 212 | 908 | 295 | 158 | 43 |
| `attack` · Pursuit without reactive movement or cover | 95 | 17 | 16 | 423 / 175 | 967 | 273 | 150 | 17 |
| `counter` · full Pursuit 12 | 98 | 16 | 14 | 492 / 204 | 988 | 321 | 171 | 23 |

* **Win rate and match score differ.** Pursuit won 76.56% of the bouts. Counting a draw as half a win gives 82.03%. Its mean margin was +2.25 points. Relative to the Impact mirror control the paired gain was +2.07 points, with a 95% interval of +1.63 to +2.51. Resampling used 5,000 draws of entire opening pairs.
* **Pressure is not solved.** Pursuit started 80 more strikes than Counter on these openings, almost doubled running punches from 59 to 116 and stopped gesturing. It still threw 522 fewer strikes than Impact. It scored 321 hits from 988 attempts versus 140 from 1,510. The observed match score advantage over Counter was 3.12 percentage points with a 95% interval from −5.08 to +10.94. Avoid claiming a proven advantage over Counter.
* **Motion warnings count.** Pursuit had zero confirmed falls. The maximum measured speed ratio was 0.921 and the effort ratio reached 1.0. All 23 flags came from joint travel. Both fighters stayed inside the travel and speed tolerances in 104 bouts. Pursuit won 78, lost 15 and drew 11 in that subset. Report all bouts first. Filtering would favor policies that fail on hard starts.
* **Generalization is limited.** On [32 new opening pairs against Revised 32](experiments/fighter/native5/counter/pursuit_revised.json), Pursuit and Counter each won 36, lost 11 and drew 17. Pursuit scored 167 to 92, landed 106 hits including 61 kicks and had five flags. Counter scored 178 to 90, landed 116 and had 15 flags. More attempts did not yield more hits against this opponent.
* **Mirror play is a diagnostic.** In [64 Pursuit mirror fights](experiments/fighter/native5/counter/pursuit_mirror.json), red won 22, blue 14 and 28 were draws. There were 70 scored kicks and 40 bouts where both stayed within tolerances. Investigate seat bias with mirrored starts and independent memory. Mirror wins alone cannot establish progress.

### Defense

The [controlled panel](experiments/fighter/native5/counter/pursuit_defense.json) repeated the same requested attack against stationary and reactive versions. Neither could counterattack. Each row represents 32 openings and both seats. Each comparison lasts 95 ticks.

| Incoming command | Opening gap | Stationary hits taken | Reactive hits taken |
| --- | --- | ---: | ---: |
| 24 right jab | 0.50 to 0.61 m | 30 | 14 |
| 23 right hook | 0.425 to 0.56 m | 40 | 21 |
| 20 left hook | 0.43 to 0.57 m | 10 | 21 |
| 27 running punch | 0.75 to 0.91 m | 17 | 18 |
| Total | 256 matched attacks | 97 | 74 |

The absolute reduction was 9.0 percentage points, paired 95% interval 1.6 to 16.4 points. The report lists 40 paired cases where a hit became a miss with observed defensive motion. There were also 22 newly conceded hits and four reactive motion flags. In the full fights, enabling defense increased points conceded from 175 to 204 while increasing points scored from 423 to 492. The match score difference versus offense alone was +1.56 points with a 95% interval from −5.86 to +9.38 percentage points.

The [diagnostic](../fighter/planner/eval_counter.py) checks eligible incoming strikes starting within 0.74 m and a complete scoring window. It looks for at least 6 cm of head withdrawal or lateral movement over three consecutive 50 Hz samples and no score against or fallen state during the response. `active_dodges` additionally requires a slip signal above 0.055. This can include movement caused by the fighter's own strike. The paired test is stronger evidence. Running punches usually begin outside this diagnostic's range. A missed rush can therefore reduce hits without adding to the dodge count. Report covers, slips, lateral exits, misses and counters separately when instrumenting the next version.

### Earlier experiments worth retaining

| Experiment | Observation | Implication |
| --- | --- | --- |
| [First native scripted run](native5.md#first-scripted-benchmark) | 4,194,304 transitions, 163 wins during changing-policy training. Frozen greedy policy never attempted a strike on the development panel. | Evaluate the frozen policy in the mode used for play. |
| [Combat 33](native5.md#what-the-policy-chose) | At update 32 the greedy policy won 47 of 64 against four simple strategies. Sampled won 24. Greedy mirror play skipped kicks. | A higher action count in the registry does not ensure the policy uses them. |
| [Closer starts](native5.md#starting-distance) | Knee attempts rose from 2 to 202 in training. Greedy match score dropped from 78.1% to 64.8%. | Keep the standard opening distribution alongside any new curriculum. |
| [Impact versus Revised](native5.md#training-credit-for-impulse) | Earlier four-strategy greedy scores were 67.97% and 57.81%. Both skipped kicks. | Preserve both checkpoints as distinct opponents. This panel used the older referee. |
| [Counter 12 first comparison](experiments/fighter/native5/counter/impact.json) | 94 wins, 17 losses, 17 draws, 470 to 195 points and 34 flags. Offense alone won 100. [Revised opponent](experiments/fighter/native5/counter/revised.json) gave 48 wins in 64. | These are different starts from the Pursuit table. Use `prior` for direct paired comparisons. |
| [Pressure](experiments/fighter/native5/counter/pressure_check.json) and [Inside](experiments/fighter/native5/counter/inside_check.json) | 64 and 53 wins respectively on separate groups of 96. The latter forced more close strikes. | Retain the rejected configurations so the next search can avoid repeating them. |
| [Earlier RoboStriker study](robostriker_skills.md) | Separate Isaac Lab selector trained for 50,135,040 steps. Across 3,072 bouts per policy, 51.48% versus 50.15% was inconclusive. | Historical comparison only. The user moved the focus to this independent G1 baseline. |

## How a fight runs

```mermaid
flowchart TD
    A["Two mode 15 G1s in a rectangular RSL ring"] --> B["223 observations and 33 legal actions per seat"]
    B --> C["Recurrent planner for each seat"]
    C --> D["Optional tactical adjustments and reactive guard"]
    D --> E["Motion queue and reference preview at 50 Hz"]
    E --> F["Frozen GigaBrain tracker and bounded corrections"]
    F --> G["Delayed AGILE motors and MuJoCo Warp at 500 Hz"]
    G --> H["Native contact entries and public referee"]
    H --> I["Awarded points and confirmed falls"]
    I --> B
    I --> J["Normalized rewards to native PufferLib 5 PPO and Muon"]
    J --> C
    G --> K["Saved poses, warnings and action history"]
    K --> L["Replays and paired comparisons"]
```

The training path uses PPO logits directly. The tactical layer above is enabled in the combined evaluation and search paths. It is not trained end to end by PPO.

| Component | Read first | Relevant behavior |
| --- | --- | --- |
| Scene and robot | [arena](../simulation/arena.py), [model](../fighter/model.py), [geometry](g1_physics.md) | Rectangular RSL arena, two floating bases, 29 controlled joints each, `boxing_agile`, 72 positions, 70 velocities and 58 controls. |
| Physics | [arena.py](../fighter/planner/arena.py), [arena.cu](../fighter/planner/arena.cu), [motors](../fighter/actuators.py) | Elliptic contact, implicitfast integration, real robot contact, ten 2 ms substeps per decision. Native kernels measure torque, joint travel, speed and impulse. |
| Controller | [tracker.py](../fighter/planner/tracker.py), [punch corrections](../fighter/planner/punches.py) | Batched Torch execution of the released ONNX weights, per-robot attention history and reference frame. Torch captures control and Warp captures physics. |
| Scheduler | [task.py](../fighter/planner/task.py), [repertoire.py](../fighter/planner/repertoire.py), [boxing.py](../fighter/planner/boxing.py) | The active class is `ReferenceMatch(Combat)`. A masked command starts a complete skill or a sequence. Follow-up clips start when ready. |
| Tactical inference | [tactics.py](../fighter/planner/tactics.py) | `Frozen` implements two MinGRU layers. `Counter` adjusts action scores and writes guard, waist and joint protection targets for its own rows. `duel` steps both competitors from the same observation instant. |
| Referee | [referee.py](../fighter/planner/referee.py), [referee.cu](../fighter/planner/referee.cu) | Tags colliders, maps strike windows, updates the public state machine at physics rate and assigns normalized reward at control rate. |
| Native learning | [build.py](../fighter/planner/build.py), [bridge.cu](../fighter/planner/bridge.cu), [puffer5.py](../fighter/planner/puffer5.py), [training](../fighter/planner/train_referee.py) | Pinned upstream FP32 trainer. One native trainer per process. Pass contiguous CUDA tensors. Frozen policy inference can use multiple independent batched states. |
| Measurements | [evaluation](../fighter/planner/eval_counter.py), [defensive probes](../fighter/planner/defense_probe.py), [mirror play](../fighter/planner/counter_selfplay.py), [rendering](../fighter/planner/counter_video.py) | Evaluate controls and the candidate on common starts. Render the exact frames used for scoring. |

### Physics and controller details

* [GigaBrain WBC 0.5](https://huggingface.co/open-gigaai/GigaBrain-WBC-0.5/tree/2aba857fc8bb0415aee2433d292c5b7cd8055cdd/checkpoints/unitree_g1_model/exported) is the base. [Download code](../fighter/download.py) checks the encoder and decoder hashes. Preserve joint order, action scaling, heading transforms, 50 Hz history and separate memory for each seat. GigaBrain handles locomotion and balance. SONIC and LoRA remain background work in the [training guide](training.md). The latest fighter has no trained GigaBrain LoRA adapter.
* The [HoloBoxing glove attachments](boxing_g1.md) retain GigaBrain mass and inertia. The [Unitree mode 15 CAD audit](results/fighter/mode15-cad-audit.json) covers the convex contact shells. Each G1 uses 32 CAD shells. GigaBrain foot support and self contact proxies are retained. The official URDF alone omits some torso and pelvis coverage. Recheck geometry tags, body order and the collision display after changing an asset.
* The [AGILE adaptation](g1_physics.md#actuators) applies explicit delayed PD and a velocity dependent motor envelope at each physical substep. The 200 Hz reference samples delays 0 through 4 per actuator group, with zero arm delay. The 500 Hz arena rounds up to 0, 3, 5, 8 or 10 substeps. Preserve elapsed time when changing rate. Caps come from the stricter robot or released controller limits. There is no hardware calibration claim.
* The [CPU contact cross-check](experiments/fighter/native5/contact_check.json) compared decoders on the same solver state. The 0.000020 N number is their maximum disagreement on those first contacts. It is not a measured punch force. CPU MuJoCo is useful for checks. Batched MuJoCo Warp and native CUDA are the competition training path. mjlab is also used for specialist work.
* The arena uses a shared CUDA stream, captured buffers and one physics graph per configured batch. Avoid replacing a captured tensor with a new allocation after capture. Update its contents in place. Never overwrite robot poses during a scored exchange to create a hit or recovery.

### State and command contract

Use [the 223 field layout](../fighter/checkpoints/challenge/contract.json) together with the actual [observer](../fighter/planner/task.py) and [Combat mask](../fighter/planner/repertoire.py). The contract file belongs to the older upload protocol and also contains that protocol's opponent and starts. Its field layout is useful here. The exact interpretation of points and fall flags depends on the referee.

| Half-open Python slice or index | Meaning |
| --- | --- |
| `0:86`, `86:172` | Own and opponent state in observer heading coordinates. Includes orientation, joint position and velocity, link offsets, readiness, phase and down time. |
| `172:178`, `178:184` | Movement and limb indicators. Opponent hand and leg flags occupy `181:184`. Opponent phase is 170. |
| `184:202` | Both sets of hand and right foot velocities. No separate left foot velocity here. |
| `202:206`, `206:208`, `208` | Wall distances divided by four, relative XY divided by two and gap divided by two. Use `2 * obs[:, 208]` for metres. |
| `209:221` | Scores, score increments, decayed impulse, contact age, fallen and guard flags. The older guard skill flag does not fully describe the reactive posture. |
| `221`, `222` | Remaining time fraction and point lead divided by ten. |

Use `repertoire.COMMANDS` for external actions, `PLANS` for the queue and `NAMES` for internal clips. An action ID and a clip ID can be different. The older [planner constants](../fighter/planner/__init__.py) still describe a different registry, including a different ID 18 and ID 32. Match the complete registry when loading a checkpoint.

| IDs | Commands in order |
| --- | --- |
| 0, 1 | Continue, neutral |
| 2 through 7 | Forward, backward, strafe left, strafe right, turn left, turn right |
| 8 through 15 | Forward, backward, strafe left or strafe right, each combined with a left or right turn |
| 16 through 19 | Left side kick, left front kick, right side kick, right knee |
| 20 through 24 | Left hook, left jab, double uppercut, right hook, right jab |
| 25 through 28 | Left jab and right uppercut, six punches, run and punch, left and right jab |
| 29 through 32 | Left and right hook, left hook and right jab, double hook, emote |

Action 0 remains legal while a clip is busy. Keep updating recurrent state at 50 Hz. The combat mask restricts range, heading, walls, readiness and combinations. For example, 18 needs a gap from 0.49 to below 0.72 m and bearing under 0.28 rad. The knee requires below 0.45 m. The running punch is restricted to gaps above 0.74 and below 1.12 m with small bearing. Log how often a move was legal before blaming the learner for ignoring it. Count strike starts separately from selected commands and 50 Hz continuation ticks.

## Referee and scoring

The relevant upstream target is the public G1 physical experiment on the PufferLib fork. The implementation uses the [G1 sources at 05558657](https://github.com/xinpw8/PufferLib/tree/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1), specifically [hit detection](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/g1_hit_detector.c), [fight state](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/g1_fight_state.c) and [normalized reward](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/native5/normalized_reward.h). [build_referee.py](../fighter/planner/build_referee.py) fetches 11 pinned files, checks SHA256 and compiles the local wrapper. The fork's T800 release, recorded trajectory PPO experiments and compact surrogate runs are separate. See the [earlier source audit](native5.md#source-audit). Its one-point referee paragraph describes the older experiment.

| Event | Award |
| --- | ---: |
| Legal hand strike | 1 |
| Legal foot or shin strike | 2 |
| Opponent clears a count classified as a slip | 3 |
| Knockout on count expiry | 5 |

At 50 Hz the reward is `clip((own_new_points - opponent_new_points - own_new_confirmed_fall) / 100, -1, 1)`. The fall term is a one-time event. There is no separate per-kick bonus, opponent fall bonus, terminal win reward or reward for pressing a button. Preserve this configuration. Any reward change needs a separate experiment and score report.

1. `gather` deduplicates geometry pairs, handles floor contacts and detects entry after separation. It counts up to 16 directed entries per world per substep. Overflow is an error. Contact ordering is canonicalized.
2. `judge` supplies measured body position and the raw linear components of Warp's COM-referenced `cvel`, matching the public measurement convention. This is different from glove surface speed and from contact force. Scoring requires a new contact, relative speed at least 1.75 m/s, eligible upright states, an active round, a scoring zone and compatible strike intent. Zones include the head, torso, pelvis and hips. A block on a forearm is not a legal target.
3. Intent comes from the current clip's local apex, lead, release and limb in `IMPACTS`. The ramp threshold is 0.2. The public detector applies a 300 ms body cooldown and prevents reuse of a scored move and apex. The approach test for knockdown attribution separately requires a standing target, projected approach of at least 2 m/s and more approach from the striker than the target.
4. The integration uses a 1 second warmup and a single timed segment. It ends on a reset request, round or fight boundary, or the configured time limit. There is no integrated get-up controller, recovering flag sequence or complete best-of-three match loop. The synthetic GPU fixture exercises a count-out. The main panel had no falls. Do not claim validation of live slip recovery or all referee paths.
5. The ordinary [upload arena](g1_policy_arena.md) still gives a point for the complete signed forward impulse window reaching 1 N·s in 100 ms. Its fall and boundary loss rules differ. The diagnostic impulse accumulator still runs during the new referee tests. It provides features and measurements, while referee points determine the reported result.

A referee score is evidence that the rule fired. It does not measure transfer of momentum by itself. Report peak force, signed impulse per attempt including misses, delivered and received impulse, target displacement relative to matched no-contact controls, saturation, travel, balance and recovery separately. A short solver spike can be dramatic but carry little impulse. Keep the physics, timestep, target geometry, motor limits and contact solver fixed for paired motion trials.

## Training, search and checkpoints

### How Pursuit 12 was produced

1. [Native base](../fighter/planner/build.py) uses official PufferLib 5 at `64e45702080a4fd60873ba0fbd0de6f08a16520b`. The public fork's own build pinned a different revision. The local bridge calls native PPO, GAE and Muon with two 256-wide MinGRU layers, 223 inputs, 33 actions plus value, minibatches up to 8,192, replay ratio 1, cosine learning rate schedule, entropy 0.001, gamma 0.9998844821426083 and lambda 0.9978673240629938.
2. [Reference adaptation](../fighter/planner/train_referee.py) initializes the learner's weights from Impact 32 and uses a separate greedy frozen Impact 32 opponent. Alternating worlds put the learner in opposite seats. The run used 256 arenas, a 256 tick horizon, 12 updates, seed 834591, initial learning rate 0.00045 and 512 tick segments. That is 786,432 learner transitions, not 786,432 independent tactical choices. A large fraction of frames can only continue an existing clip.
3. The [training log](experiments/fighter/native5/counter/progress.jsonl) contains 12 updates totaling 234.36 seconds inside the logged loop, about 3,356 learner transitions/s. This excludes setup and evaluation. Odd updates are at the segment midpoint. The last sampled training batch had a negative mean margin. The greedy PPO comparison improved on the baseline but still did not kick.
4. [Cross-entropy search](../fighter/planner/search_counter.py) evaluated four generations of 24 candidates on 12 paired openings each, 2,304 ten-second bouts. Selection utility was margin plus 0.7 times its sign, plus 0.16 per hit and 0.055 per attempt, minus 0.7 per point conceded, 3 for excess joint travel and 8 per confirmed fall. The search uses a strict greater-than test for 0.02 rad while evaluation uses greater-than-or-equal. Keep that difference visible. Search utility is separate from PPO reward.
5. [Guard selection](../fighter/planner/select_counter.py) tested four configurations for each generation winner on 24 new pairs. Counter 12 is index 2 in [selection.json](experiments/fighter/native5/counter/selection.json). [Pressure](../fighter/checkpoints/challenge/pressure12.json), [Inside](../fighter/checkpoints/challenge/inside12.json) and [Pursuit](../fighter/checkpoints/challenge/pursuit12.json) reuse the same weights. Their [screen](../fighter/planner/pressure.py) changes tactical settings. Pursuit is index 12 in [pursuit.json](experiments/fighter/native5/counter/pursuit.json), using development seed 937155.
6. Both seats in the final mirror replay use the same frozen combined controller with independent state. This was an evaluation. No Pursuit league or multi-day self-play training run has been completed.

### Tactical parameter map

The [parameter file](../fighter/checkpoints/challenge/pursuit12.json) is positional. Keep its file and interpreting code together. Prefer named fields plus a compatibility loader when extending it. Changing the array length can silently select a different code path, especially the `len == 27` pursuit block.

| Indices | Meaning |
| --- | --- |
| 0 through 4 | Kick score increment and minimum gap, right hook, right jab and left/right hook combination biases |
| 5 through 8 | Roll, lean, repeated kick cost and joint travel reserve |
| 9 through 11 | Forward bias, turning bias and end of the windup phase |
| 12 through 14 | Tracker preview weight, arm cover and dip |
| 15 through 20 | Filter long-range windups, rush, alternative punch response, repeat cost, emote penalty and entry |
| 21 through 23 | General strike preference, short hook bias and kick delay |
| 24 through 26 | Pursuit preference, close combination preference and extra repeat cost |

Pursuit adds about 2.88 to the right kick logit when the gap exceeds 0.606 m and legal masking still permits it. The joint reserve is 0.16. Pursuit preference 6 suppresses gestures and favors a legal strike, a running punch or an approach according to range. The last two settings are zero. The guard checks opponent hand indicators, phase below 0.46, gap below 0.74 m and current movement. It smooths roll and lean commands and adds bounded corrections before the delayed motors. The long-range filter uses the previous phase to remember where an attack started. Never inspect an opponent's future command.

This matters for fair competition. Pursuit can change the tracker preview, waist target and soft-stop correction in addition to picking a categorical action. Frozen controls lack those changes. The measured result compares complete controller packages. To measure tactical policy quality alone, give both sides the same low level assists and compare identical interfaces. The attack-only row still retains the joint protection and offense settings.

### Checkpoint identities

| Artifact | SHA256 |
| --- | --- |
| `fighter/checkpoints/challenge/counter12.npz` file | `a907c1e55884d4c3620661f70242ac02b9ce71d83e9023a9994d25d0567083c2` |
| `fighter/checkpoints/challenge/pursuit12.json` file | `0f4dbc8b79b6ee64a9f3fd755f11e54181d66dc777022b0c5218fcfad5a19f94` |
| Local `ref_policy/step_000012.npz` full training checkpoint | `fd4bb552a19ba9a43fa927f30373ebf7a6eec7ff4000cb882ce077a9963fbe10` |
| Counter and Pursuit weight buffer | `77efe3c9e3e1dd3e0ee1533d33f14a56180e1cf88fd4268038e1953f9a8fefef` |
| Impact 32 weight buffer | `4fafdb05e2fc36cd844398edba3d9feb64aaae6b0c2c6cee0068b08bb4d3122c` |
| Revised 32 weight buffer | `bb67bfe88becc49a2ab0cab40f3d324e712c778b228c5071da4e95207b7f7041` |
| Revised motion registry digest reported in the panel | `3e1378d77edea47557c3fdb1bafd88940d1b5b4d4f5e12682c6f7c5bf1d7a24b` |

`eval_counter.weight_sha` hashes the weights array, not the container. The trainer saves weights, optimizer momentum, sampler, counters and recurrent carry plus metadata. The checked-in export contains inference weights, revision, ordered actions and source digest. It lacks optimizer state. [evaluate.weights](../fighter/planner/evaluate.py) installs only weights into a fresh trainer at epoch 0. [Trainer.load](../fighter/planner/puffer5.py) checks epochs, learning rate, action order, seed, revision, world count and horizon for full restore.

### Recreate the experiments

Use a new directory below `$s`. The training and search modules create their leaf directories and refuse existing ones. These commands start real GPU work. Inspect the active jobs, output, disk and STOP files first.

```bash
exp=$(mktemp -d "$s/adaptation.XXXXXXXX")
"$py" -m fighter.planner.train_referee "$exp/policy" --worlds 256 --epochs 12 --seed 834591 --rate 0.00045
ckpt="$exp/policy/step_000012.npz"
"$py" -m fighter.planner.search_counter "$exp/search" --checkpoint "$ckpt" --seed 327451 --rounds 4 --count 24 --pairs 12
"$py" -m fighter.planner.select_counter "$exp/search" "$exp/selection.json" --checkpoint "$ckpt"
"$py" -m fighter.planner.pressure "$exp/pressure.json"
"$py" -m fighter.planner.pressure "$exp/inside.json" --inside
"$py" -m fighter.planner.pressure "$exp/pursuit.json" --pursuit
```

The first three commands exercise newly trained weights. The last three intentionally use the published Counter settings and checkpoint. The search and screen write arrays of candidates. They do not automatically publish a winner or train another PPO agent. Never assume index 12 will win an independent rerun. Record the chosen parameters and checkpoint explicitly. Before training another family, make `pressure.py`, `defense_probe.py` and `counter_selfplay.py` accept a checkpoint argument. Today the last two accept different settings but still load the fixed `CHECKPOINT`.

**Resume caveat.** `train_referee` starts from Impact on each invocation. It does not expose a resume option, a STOP loop or a configurable initial checkpoint. The older supervised trainer and skill worker have different resume paths. For a new full run, add explicit initialization and resume modes, a manifest and atomic progress. For exact continuation either save environment, tracker, opponent, referee and delayed motor state or restart at a documented reset boundary with correct terminal handling. The completed 12-update cosine schedule has ended. A new warm start needs an explicit new schedule. Do not label it an exact resume.

### Performance context

The [original reference experiment](native5.md#first-scripted-benchmark) used 512 arenas, 512 ticks, 16 updates, seed 419, initial rate 0.0001, a scripted opponent and a 120 second clock. It averaged 5,864 learner transitions/s on this shared machine. The [upstream physical report](https://github.com/xinpw8/PufferLib/blob/05558657729a3776f693a795cbac0806efd12912/ocean/rek_g1/native5/validation/observable-balance-physical-training-20260921.md) used different hardware and assets. Its approximately 6,161 transitions/s and changing-policy outcomes are context, not a head-to-head target we have beaten.

The [batch sweep](experiments/fighter/native5/scale.json) covers 16 to 1,024 worlds. [Timing](experiments/fighter/native5/timing_128.json) separates controller and solver work. Those runs predate the integrated G1 referee. Reprofile the new path before claiming throughput improvements. Measure after compilation and warmup, disclose sharing and count learner transitions separately from arena ticks and physics substeps. Mirror play can generate two player samples per arena tick. A single-learner versus frozen run generates one. Keep CPU snapshots, rendering and full trace capture out of the training hot path.

## Evaluation and replay

The numbers in the table are useful regression checks. They are now known results. Reserve new seeds and opponents for future promotion decisions. Do not iterate against the final test panel. The recorded reports include the actual sampled gaps, delays and yaw. Warp contact outcomes can vary slightly even on repeated seeds.

### Repeat the frozen panels

```bash
panel=$(mktemp -d "$s/pursuit-eval.XXXXXXXX")
"$py" -m fighter.planner.eval_counter "$panel/impact" --params "$cfg" --seed 5714621 --pairs 64
"$py" -m fighter.planner.eval_counter "$panel/revised" --params "$cfg" --seed 7235643 --pairs 32 --opponent revised
"$py" -m fighter.planner.defense_probe "$panel/guard" --params "$cfg" --seed 618154 --pairs 32
"$py" -m fighter.planner.counter_selfplay "$panel/mirror" --params "$cfg" --seed 8538741 --worlds 64
"$py" -m fighter.planner.counter_video "$panel/impact" "$panel/fight.mp4" --bout 10
"$py" -m fighter.planner.counter_video "$panel/guard" "$panel/defense.mp4" --probes 10 108 170
"$py" -m fighter.planner.counter_video "$panel/mirror" "$panel/mirror.mp4" --bout 40
```

`eval_counter` allocates all comparison worlds together. With 64 pairs and five variants there are 640 two-G1 worlds. A 600 tick bout takes 6,000 physics substeps plus 500 settling substeps. The other opponent is always selected by `--opponent`. The `impact` row always denotes the reference contestant, including when its opponent is Revised. The `prior` row is currently emitted only for longer tactical settings with the bundled checkpoint. It denotes Counter 12, never Pursuit. For a new candidate add a distinct frozen Pursuit row under exactly the same conditions. The evaluator's full reports include per-strike defense events. The committed compact copies omit that list.

### Evidence map

The [published folder](experiments/fighter/native5/counter) contains the compact reports, search rounds, settings screens, training log, six videos and [replay traces](experiments/fighter/native5/counter/replays.npz). Local directories below are relative to `fighter/output/planner`. They are ignored by Git.

| Evaluation | Seed | Local directory | Published result or selected example |
| --- | ---: | --- | --- |
| Counter vs Impact | 7340103 | `counter_holdout` | [128 bouts](experiments/fighter/native5/counter/impact.json), [bout 70, 8 to 3](experiments/fighter/native5/counter/counter.mp4) |
| Counter vs Revised | 7504420 | `counter_revised` | [64 bouts](experiments/fighter/native5/counter/revised.json) |
| Counter defense | 550613 | `defense_holdout` | [256 probes](experiments/fighter/native5/counter/defense.json), [14, 102, 188](experiments/fighter/native5/counter/defense.mp4) |
| Counter mirror | 8750133 | `counter_selfplay` | [64 bouts](experiments/fighter/native5/counter/selfplay.json), [bout 55, 5 to 4](experiments/fighter/native5/counter/selfplay.mp4) |
| Pressure and Inside | 2261081 and 430964 | `pressure_check`, `inside_check` | 96 bouts each, different openings |
| Pursuit vs Impact | 5714621 | `pursuit_check` | [128 bouts](experiments/fighter/native5/counter/pursuit_check.json), [bout 10, 8 to 2](experiments/fighter/native5/counter/pursuit.mp4) |
| Pursuit vs Revised | 7235643 | `pursuit_revised` | [64 bouts](experiments/fighter/native5/counter/pursuit_revised.json) |
| Pursuit defense | 618154 | `pursuit_defense` | [256 probes](experiments/fighter/native5/counter/pursuit_defense.json), [10, 108, 170](experiments/fighter/native5/counter/evasion.mp4) |
| Pursuit mirror | 8538741 | `pursuit_mirror` | [64 bouts](experiments/fighter/native5/counter/pursuit_mirror.json), [bout 40, 4 to 3](experiments/fighter/native5/counter/mirror.mp4) |

All bout IDs are zero based. Use the archived traces for the exact published poses. The MP4s are 1280 × 720, H.264, 50 fps, normal speed. The two defense montages have 285 frames each. Each uninterrupted fight has 600 frames. The renderer hides an obstructing foreground rail at render time. Collision geometry remains in the physical simulation.

```bash
replays=$(mktemp -d "$s/replays.XXXXXXXX")
for clip in pursuit mirror evasion counter selfplay defense; do
  "$py" -m fighter.planner.counter_video "$out" "$replays/$clip.mp4" --published "$clip"
done
```

### How to inspect a failure

On the original machine the full local traces allow a new video without retraining. The compact public archive contains selected examples only. Re-simulate from the recorded start if the original full files are missing, and label that result as a rerun.

```bash
"$py" -m fighter.planner.counter_video "$s/pursuit_check" "$replays/ankle.mp4" --bout 50
"$py" -m fighter.planner.counter_video "$s/pursuit_defense" "$replays/left_hook.mp4" --probes 170
```

In `counter.npz` the `trace` array has shape `[worlds, ticks + 1, 111]`. Frame zero is the settled pose. Each later row records the action and resulting state. For a normal paired evaluation use the row's `seat` field. In a mirror report `counter` is red, `other` is blue. In the defense array the first half is stationary, the second is reactive. `replays.npz` instead stores arrays by published clip name. The search uses a shorter trace with different offsets.

| Columns in the full trace | Interpretation |
| --- | --- |
| `0:72` | Two 36-value MuJoCo qpos blocks. Each has root xyz, quaternion wxyz and 29 joints. |
| `72:88` | Two 8-value blocks. Points, confirmed fall count, fallen state, hand awards, leg awards, other award points, physics step, active count. Score columns are 72 and 80. |
| `88:90`, `90:92`, `92:94`, `94:96` | Selected actions, started clips, current clips, current clip frames, all in seat order. |
| `96` | Terminal flag. Stop on the first terminal frame. |
| `97:101` | Running maximum speed ratio and joint overtravel in radians for red, then blue. |
| `101:105`, `105:111` | Two waist command offsets per seat, then two world head positions. |

This read-only diagnostic reproduces the action histogram and first warning clips from the full local panel. It also checks the consistency of the terminal scores. A flag first appearing during a clip does not identify which move caused it.

```bash
"$py" - <<'PY'
from collections import Counter
import json
from pathlib import Path
import numpy as np
from fighter.planner.repertoire import COMMANDS, NAMES

folder = Path("fighter/output/planner/pursuit_check")
report = json.loads((folder / "report.json").read_text())
with np.load(folder / "counter.npz", allow_pickle=False) as archive:
    trace = archive["trace"]
choices, first_flags = Counter(), Counter()
for x, row in zip(trace, report["bouts"]["counter"], strict=True):
    seat = row["seat"]
    x = x[:row["ticks"] + 1]
    assert x[-1, 72 + 8 * seat] == row["points"]
    assert x[-1, 80 - 8 * seat] == row["against"]
    choices.update(COMMANDS[int(a)] for a in x[:, 88 + seat] if a)
    bad = np.flatnonzero(x[:, 98 + 2 * seat] >= 0.02)
    if len(bad):
        first_flags[NAMES[int(x[bad[0], 92 + seat])]] += 1
print(choices)
print(first_flags)
PY
```

In the original Pursuit panel the first warning was visible during a right side kick in 14 of 23 flagged bouts. Only 20 of the 23 had a corresponding pose beyond tolerance in the 50 Hz qpos samples. Left ankle roll crossed in seven, left ankle pitch in two, right ankle pitch in two and waist roll in four. Some bouts crossed more than one limit. These counts come from a separate pass over the locally stored poses. The 500 Hz running maxima remain authoritative. Similarly, 26 of Counter's original 34 warnings first appeared during a right kick. Compare controls on the same starts before assigning cause.

## Motion tracking and physical contact

The user wants dynamic motion, credible momentum transfer to another simulated G1, balance through contact and a return to guard. A fast wrist in free space or a large reward does not establish that. Start by showing the kinematic reference at normal speed and checking feasibility. Then show the actual rigid body rollout at the same rate. Label them clearly.

### Where the motions came from

* [Kimodo generation and qualification](fighter.md#generate-and-qualify-a-skill) uses the [stored provenance](../fighter/skills/provenance/generation.json). The original G1 candidates used sparse keyframes, seed 42, 30 Hz generation and 50 Hz prepared controls. Text labels are descriptions. Local text conditioning encountered a gated base model dependency even when using the LLM2Vec adapter. Do not assume that access was granted. Pose conditioning remains usable.
* [Retargeted boxing references](g1_strike_tracking.md) used existing G1 punch data from RoboStriker and a right kick example from NVIDIA. [The fitter](../fighter/specialists/retarget.py) places the limb using inverse kinematics, controls the support stance and blends entry and recovery. The source of a reference motion does not determine the tracking policy. Keep GigaBrain in control.
* [Video and operator collection](collection.md) includes one partial high guard reconstructed from reviewed landmarks in a livestream. Depth and base support were uncertain. The user prefers original livestreams over YouTube reuploads. Use only authorized footage and motion data. GVHMR and FlowHMR estimate human motion, UMR or GMR can retarget, and ProtoMotions contains useful motion resources. These are possible inputs, not evidence that the final fighter was trained on scraped gameplay. Preserve licenses and provenance. Do not import copyrighted game assets.
* [Footwork](native5.md#step-length-and-reach) uses a measured walk clip and a shorter step near the opponent. A full step at 0.65 m crossed tolerance in the original comparison. The shorter step retained duration and scaled travel and sagittal movement to 43%. Near boundaries or during a step, check masks before changing action preferences.

### Specialist findings

The [SuperMimic object branch](https://github.com/lamb97/supermimic_humanoid/tree/4a85658c95390ba90b3b9a9564a25352b24199ab) is a separate training environment. The object implementation, simulator plugin and checkpoint layout differ from the tracked `external/supermimic_vibed` sources. See [contact specialists](g1_specialists.md), [retargeting](g1_strike_tracking.md) and [strike speed](g1_strike_speed.md). The simulator uses a moving or compliant pad for specialist work and a separate G1 for transfer tests. The specialist does not replace the nominal controller in the published fight. The registered jab corrections use the verified left punch actor with a reflected mapping for the other arm. Hooks, rushes and kicks must be evaluated by their own route.

The original machine contains four completed `retargeted_v2_impact_*` jobs at 20,000 iterations and a local comparison in `fighter/output/specialist/strike_reviews/020000/summary.json`. All 12 fitted, half and full correction entries in `checks` were ineligible. This is a fixed development panel of 96 attempts per condition, seed 263810. The following numbers are local evidence. The earlier published report covers other iterations.

| Skill | Existing impulse | Fitted | Half correction | Full correction |
| --- | ---: | ---: | ---: | ---: |
| Left punch | 2.35 | 2.38 | 2.35 | 2.09 |
| Right punch | 2.10 | 2.72 | 2.71 | 2.55 |
| Right kick | 3.36 | 4.42 | 3.31 | 1.97 |
| Right knee | 0.47 | 0.73 | 0.50 | 0.13 |

Values are mean forward N·s per attempt, including misses. The fitted kick and original side kick are different trajectories. The full correction kick landed 29 times versus 52 for the fitted version. The full knee landed five times versus 21. More iterations alone did not rescue these settings. The [separate speed search](g1_strike_speed.md) shortened kick time to contact from 0.88 to 0.58 seconds, with a tradeoff in travel warnings. Refined practice candidates are separate from the latest default fight library. `ReferenceMatch(fast=True)` is an experimental route. The published evaluation defaults to `fast=False`.

For new skills, save the source digest, joint map, rate, coordinate frame, entry stance, timing, recovery and motion digest. Verify displacement, joint position and speed, tracking error, effective torque, saturation and return to nominal. Compare matched trials with and without contact, different target masses and compliance, guards, opposing strikes and disturbances. Keep the 40 N push checks as small regression tests. Run both seats and count misses. Verify combinations, transitions and GigaBrain handoff before running tactical PPO. The [motion screen](../fighter/planner/skill_search.py) checks recovery, speed at most 1, overtravel below 0.02 rad and saturation below 0.05. Its pass metric is stricter than the simple bout warning.

Action amplitude and time are separate. A 0.3 action scale does not guarantee a motion taking three times as long. Use explicit reference timing or resampling for speed experiments and preserve controller frequency. Do not infer hardware readiness from successful contacts.

## Workers and scheduled reviews

There are three separate processes to understand. The completed tactical experiment is a finite Python job. A recurring motion worker tests other candidates. A review automation can inspect progress, but its existence does not establish that it has filesystem or GPU access. Check all three before saying training is active.

```bash
tmux list-panes -a -F '#{session_name} #{pane_current_command} #{pane_current_path}'
ps -eo pid,etimes,pcpu,args | grep -E '[f]ighter\.(planner|specialists|league|challenge_server|eval_server)'
cat "$s/skill_loop/status.json" "$s/skill_loop/published.json"
tail -20 "$s/skill_loop/last.log"
tail -2 "$s/ref_policy/progress.jsonl"
ls -lt "$s"/supervisor*.json
find fighter/output -maxdepth 3 -name STOP -print
nvidia-smi --query-gpu=name,utilization.gpu,memory.free --format=csv
df -h .
```

* [run_skills.sh](../fighter/planner/run_skills.sh) holds a schedule lock, invokes [skill_loop.py](../fighter/planner/skill_loop.py) and waits 300 seconds after each cycle. The worker takes its own lock, checks available resources and resumes incomplete stages. A quiet log while sleeping is normal. Compare timestamps, status, stage files and active PIDs before restarting it.
* [skill_search.py](../fighter/planner/skill_search.py) rotates left front kick, right hook, right knee, left hook, left side kick and right side kick. Screening, confirmation, command regression and training are separate decisions. The worker uses the earlier revised Combat 33 trainer and its fixed panel. It does not update the Pursuit checkpoint, parameter file or new referee. A cycle number is not a PPO update count.
* Through cycle 217, the local ledger had 202 confirmation rejections, 11 admission rejections and 4 candidates sent to training, cycles 4, 8, 22 and 70. Cycle 70's left hook scored 0.671875 greedy and 0.515625 sampled on that earlier panel. This is a lead to evaluate under the newer rules. It is not in the published Pursuit configuration.
* [supervise.py](../fighter/planner/supervise.py) owns older finite queues. [report.py](../fighter/planner/report.py) builds the HTML diary. [strike_reviews.py](../fighter/planner/strike_reviews.py) checks complete sets of retargeted specialist checkpoints. None is a general resume manager for `train_referee`.
* Respect `fighter/output/planner/STOP`, `fighter/output/planner/skill_loop/STOP` and the older specialist and state league STOP markers in their respective worktrees. Never delete a marker left by the user. The standalone training and evaluation scripts do not all enforce those flags. Check before launch.
* Only if the worker has been interrupted, is expected to run, the selected branch is correct, no other instance or lock owner exists and there is no pause, the documented launch is `tmux new-session -d -s g1-native5-skills -c "$PWD" 'exec bash fighter/planner/run_skills.sh'`. The launcher is persistent. Reattaching to a session is preferable to duplicating it.
* The opt-in `PUBLISH_REVIEW` file enables bounded hourly summaries to [skill_review.json](https://github.com/katari16/robot_fights_rl_lab/blob/native5-results/skill_review.json). Even the review command can enter the publish code when this marker exists. Read the stored JSON for a read-only review. Do not treat this summary as a backup of full checkpoints. [publish.py](../fighter/planner/publish.py) accepts specific earlier runs and checkpoints. Extend it explicitly before using it for new experiment families.

For a new multi-day run, plan a bounded queue with one owner, deadline, resource checks, heartbeat, finite-metric checks, atomic checkpoint writes, retry limits, evaluation thresholds and a stop mechanism. Keep an immutable comparison. Verify at least one restart and one scheduled evaluation before leaving it unattended. Inspect the GPU and storage again during long runs. If a scheduled review lacks machine access, report the timestamp and evidence available from the repository. Do not infer new progress from an old log or schedule.

## Viewers, submissions and human play

| Service | Purpose | Important distinction |
| --- | --- | --- |
| [Policy arena](g1_policy_arena.md) on 18774 | Username, ONNX upload, fixed Impact 32 opponent, eight ranked bouts, practice, history, mjswan replay | Legacy `rsl.impact32.v1` scoring. No live Pursuit option yet. |
| [Controller evaluation](controller_eval.md) on 18770 | Requested skills, matched clean and pushed trials, timeline, downloadable measurements | Low level joint controller. One float32 `obs[1,537]` to `action[1,29]`. |
| [League spectator](state_league.md#watch-self-play) on 18773 | Earlier self-play, controller and timing experiments | Different arena interface and observation size. |
| [Collection](collection.md) on 18769 when launched | Keyboard or browser gamepad, recording, dataset export | Earlier five-action opponent. Optional extra human guard. |
| [Original arena](simulation.md) on 8765 when launched | Kinematic inspection, mjswan and scene setup | Useful to check references. It does not establish physical performance. |

For a provisioned loopback service use an SSH local forward from the laptop. Substitute the host alias if needed. No public listener or inbound firewall rule is needed.

```bash
ssh -N -o ExitOnForwardFailure=yes -L 18774:127.0.0.1:18774 YOUR_SSH_HOST
```

Open `http://127.0.0.1:18774/` in a browser. If the original service is stopped, check no other process owns that port, then run `"$py" -m fighter.challenge_server --checkpoint "$s/impact32_export.npz" --no-browser` from the provisioned worktree. Restarting loses queued and running matches. Preserve private uploads and history.

The [planner contract](../fighter/checkpoints/challenge/contract.json) expects float32 `obs[1,223]` and `mask[1,33]` and returns `logits[1,33]`. Recurrent pairs `state_NAME` and `next_NAME` have matching fixed shapes. Zero them per bout. Host masking and deterministic argmax resolve simultaneous actions. The [example Revised 32 ONNX](../fighter/checkpoints/challenge/revised32.onnx) is a working starting point. [starter.py](../fighter/planner/starter.py) and [export_planner.py](../fighter/planner/export_planner.py) show example and trusted-checkpoint paths.

Keep [untrusted inference](../fighter/onnx_worker.py) isolated through the [worker](../fighter/worker.py). Never deserialize uploads as pickle or accept arbitrary Python. Retain the single-file limit, shape, dtype, finite-output, graph and resource checks. Usernames are labels, not authenticated identities. Keep uploads outside static files. No public deployment has been approved.

**For a Pursuit competition mode**, version the protocol, referee, motions and assistance rules together. Keep the v1 standings unchanged. A raw ONNX export of the recurrent network omits the tactics, guard preview and waist target. Provide the same frozen posture assistance to both players or define a separately versioned action interface. Validate deterministic step-by-step parity, independent state, action legality, score events, downloads and playback. Show the checkpoint digest, skill, score, timer, warnings and result. Require identical pre-action state timing for humans and agents.

The original operator collector uses A, S, D and G for left punch, right punch, right kick and guard with optional H for the livestream guard. Preserve focus loss, disconnect, heartbeat, reset and recording behavior. In the new interface map movement, turning, guard and combinations to the same legal scheduler. Record requested and accepted commands separately, player perspective, timestamp, control tick, mask, observation, opponent identity, motion hash, seed, score events and final outcome. Keep whole sessions together in dataset splits. The existing demonstration is a scripted test. It is not evidence that a human imitation dataset or adversarial learner has been trained.

## Next experiments

These are proposed experiments. No improvement is claimed until measured.

### 1. Diagnose defense by incoming side

Run the short smoke test, then read the current controlled probe and inspect the failed left hook. Make the reaction selectable by incoming hand while keeping the checkpoint, actions, strike library, low level controller, reserve and opponent unchanged. Compare stationary, current, cover only, lean only and a left-side-specific timing change. Distinguish hook and jab preparation from observed motion, without looking at future commands. Use new development openings with both seats. Extend the panel with left jabs, kicks, combinations, feints, changing range and delayed counterattacks.

The most useful decision is whether the left hook failure rate drops without losing the right jab and hook gains. Follow with full bouts against frozen opponents and a paired guard-off control. Record hits prevented and introduced, score conceded, ability to counter, balance and time to recover. A selected successful slip is insufficient.

### 2. Locate joint failures at physics rate

Keep the existing running maximum for compatibility. Add a diagnostic recording joint ID, world, side, substep, sign, measured angle, target, phase, speed, effort and contact context at first or worst excursion. Test synthetic violations in both seats and a no-violation case. Verify instrumentation alone leaves scores and simulated motion unchanged within expected GPU variation.

Start with the support ankle on the right kick, then inspect elbow and waist excursions. Compare changing only the recovery segment, stance or soft-stop preview, with the same controller and openings. Check the opponent as well. Keep the 0.02 rad reporting threshold fixed. Re-run combinations and recovery before promoting a new clip.

### 3. Learn decisions beyond the three dominant strikes

Record legal choices, conditional entropy at actual decision points, repeated action runs, successful combinations, time spent turning, gap distribution, time to re-engage and counterattack rate. Separate the frequency of a move being legal from its probability of being chosen. Check for frozen-agent exploits by evaluating repeated right hook, left jab, right jab, kick and rush strategies in addition to the current Impact, Revised and Pursuit controls.

Keep PPO reward fixed for the next comparison. Give the learner repeated access to situations where the current policy is weak, including both stances and approach angles, with an unchanged standard panel. For reference-state initialization, first capture dynamically settled states with valid velocities, contact context, motor history and tracker state. A pose alone is incomplete. Keep training states disjoint from evaluation starts.

Consider distilling the combined controller or learning residual tactical decisions on top of frozen weights. Compare action agreement, legal masks, hidden state and entire bout results after distillation. If the learner or exported graph cannot issue guard corrections, put them in the shared environment or document that capability loss explicitly. Do not call a hand-tuned action preference a learned combination.

### 4. Train against a population

Keep a frozen reference and old checkpoints. Train against a mixture of fixed scripts, historical policies and a lagged copy. Use fixed league snapshots and fresh random starts, alternating seats and independent memories. Track a complete cross-play matrix and grouped intervals. Add exploiters or adjust opponent sampling only after measuring repeated losses. The [FightLadder reference](https://github.com/wenzhe-li/FightLadder) motivated the high level competition design. Results from other simulators or fighting games are not comparable scores.

Before increasing episode duration, handle per-world termination and resets in the new referee. The [older reset helper](../fighter/planner/reset.py) omits this new referee's state. Clear contact entry history, scores, count and fall state, per-world clocks, clip queue, pursuit cooldown, guard filters, motor buffers, GigaBrain cache, policy memory and opponent state. Preserve the final transition exactly once. Exercise early count-outs and different termination ticks on adjacent worlds. A 6,000 tick time limit alone does not reproduce get-up or multi-round play.

### 5. Integrate and report

Once a frozen candidate survives the controlled tests, add the versioned viewer and submission path. Keep a human-readable report and extend the HTML diary. Show a normal-speed representative bout, a clear failure and a controlled comparison. Use the same camera and playback rate. Include all outcomes, definitions, sample counts, opponent identities, uncertainty and motion warnings. Keep an architecture diagram current. A concise progress update should identify the decision, evidence and next experiment.

## Tests and delivery

The following two processes covered seven referee and 44 existing regression tests in the verified environment. GPU flags matter. An unflagged run can skip the native checks.

```bash
G1_RULES_GPU=1 "$py" -m unittest fighter.tests.test_referee
G1_NATIVE_TEST=1 G1_BOX_TEST=1 G1_PUNCH_TEST=1 "$py" -m unittest \
  fighter.tests.test_planner_combat fighter.tests.test_planner_boxing \
  fighter.tests.test_planner fighter.tests.test_challenge \
  fighter.tests.test_planner_skills fighter.tests.test_planner_punches
```

The [referee tests](../fighter/tests/test_referee.py) cover strike metadata, head motion, grouped resampling, reward, contact separation and deduplication, scoring and count-out fixtures, and native versus batched inference. They do not prove full match equivalence. After model, motor or collision edits, repeat the [physics validations](native5.md#reproduce), geometry and actuator checks, [combat tests](native5.md#reproduce-the-combat-run) and real two-body rollouts. Use a fresh output location or preserve prior validation artifacts first. After viewer changes, run the [browser check](../fighter/tests/check_challenge_browser.py) with a real submission.

For every new run save a short manifest with date, code revision, hypothesis, the one change, environment versions, opponent and motion digests, seed split, training or evaluation mode, batch size, steps, elapsed time, throughput, status and output paths. Record failures. Distinguish total transitions, policy decisions, physical substeps and complete bouts. Evaluate greedy and sampled behavior separately. Use the same frozen reference on each fresh paired panel.

For a promotion decision, review the following evidence.

- Check full match outcomes, separate win rate and half-draw score, per-opponent margins, grouped confidence intervals, available actions, repetition, contact success, impulse, counters, falls, recovery and both robots' warnings.
- Include fixed controls and at least one opponent excluded from tuning. Keep the original result visible when a rerun differs. A changed motion, action mask, controller or referee defines a new comparison.
- Verify report totals against individual rows, actor hashes against loaded weights and displayed scores against the saved trace. Confirm duration and original 50 fps. Include a normal-speed video early in the documentation, with failures linked nearby.
- Preserve the original baseline and raw evidence locally. Publish selected portable artifacts and concise notes to the personal branch. Verify the remote head and open PR after pushing. Do not misrepresent a local script, background schedule, mirror bout, synthetic fixture or hand-picked replay as a completed training improvement.

The intended result is a reproducible competition where the same physical rules and control capabilities apply to everyone. The present system provides a working simulation, a trained planner, a measured hybrid fighter and a separate submission prototype. Full recovery, a broader learned strategy, shared-assistance competition, long-horizon league training and human play against Pursuit remain open.
