# G1 fighter baseline

[Current results and checkpoints](https://github.com/katari16/robot_fights_rl_lab/tree/state-league-results) · [First comparison](https://github.com/katari16/robot_fights_rl_lab/tree/79ec37b68f331e13b54fbc4fe054d125875d8424) · [Simulation setup](fighter.md)

Can a selector beat the best single move? The GigaBrain controller stays frozen in the league. Both robots start upright, facing each other at 0.55 to 0.75 m. The main league keeps five skills so we can compare the full training run. Separate experiments add one forward step and [train balance corrections from contact](g1_contact.md).

## Watch self play

[![Self play viewer with the two current skills, score and contact timeline](experiments/fighter/selfplay-viewer.png)](experiments/fighter/league-selfplay.mp4)

[Watch the opening bout](experiments/fighter/league-selfplay.mp4) or run the viewer below. Both G1s use the same weights. Each has its own observations, timing decision and GigaBrain controller. The simulator samples both decisions before applying either command.

The first bout uses timing update 2300 on start 365006. Blue won 4 to 3. We picked it for the visible exchanges. The other starts include long draws. Use **Next bout** to advance, **Replay** to repeat the same start, or click a scoring contact to watch from one second before it landed. The policy menu changes both sides and keeps the seed. It also lists local development leaders when their checkpoints are available.

If the viewer is already running on `hans-dev`, run this on your laptop and open [localhost:18773](http://127.0.0.1:18773).

```bash
ssh -N -L 18773:127.0.0.1:18773 hans-dev
```

For a new installation, complete the [GigaBrain setup](fighter.md#run-the-live-demo) and run these commands from the repository root. Skip the downloads if the two pinned checkpoints are already present.

```bash
set -e
git fetch origin state-league-results
d=fighter/output/state_league
mkdir -p "$d/paired" "$d/timing"
git show FETCH_HEAD:paired413.npz > "$d/paired/step_000413.npz"
git show FETCH_HEAD:timing2300.npz > "$d/timing/step_002300.npz"
fighter/.venv/bin/python -m fighter.league.footwork pushes
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 fighter/.venv/bin/python -m fighter.league.spectate --no-browser
```

Open [the viewer](http://127.0.0.1:18773) on the same machine or use the tunnel above. Python simulates new starts in MuJoCo at 200 Hz. The controller runs at 50 Hz. The server streams poses in half second batches and caches the last eight matches. mjswan plays those poses at the chosen speed. Rewinding and slow motion leave the simulation unchanged. The viewer runs separate matches and does not change training.

## Closing the distance

[![Red G1 with and without a step after the first exchange](experiments/fighter/league-footwork.jpg)](experiments/fighter/league-footwork.mp4)

[Watch the 30 second replay](experiments/fighter/league-footwork.mp4). On start 362137 the two copies of paired update 413 finished 0 to 0. In the right view, red stepped forward and won 6 to 0. We chose this example to show the change in distance. The [renderer](../fighter/league/step_replay.py) checks the actions and final score of both bouts before drawing a frame.

The first exchange often pushed both robots out of reach. In 100 of 128 diagnostic bouts the pelvises were at least 0.75 m apart at the next decision. Six follow ups with the original skills failed to score above 50% on a subset of those starts.

We took a short segment of the [ProtoMotions G1 walk](../external/ProtoMotions/data/g1-kimodo-generated/output_walk.csv) and blended it into the nominal pose. GigaBrain tracks the resulting reference in MuJoCo with the same gloves, motors and contacts. We screened 24 segments and retested four across four motor delay seeds and three push levels. The chosen step passed all 12 checks and moved forward 0.35 m on average. The 0, 40 and 80 N torso forces lasted 0.2 seconds during recovery, after the 99 frame clip. These tests cover simulation only.

The [fixed rule](../fighter/league/footwork.py) checks the opponent's current skill and forward distance at the first decision after the opener. If the opponent shows a left punch at least 0.75 m ahead, the robot waits eight ticks of 0.2 seconds each, then takes one step. Closing the gap during the wait cancels the step. We picked the delay on 16 starts from both sides. Stepping immediately lost 14 of 32 bouts. Waiting 1.6 seconds won 16, drew 16 and lost none.

| Test | Original wins / draws / losses | With step | Score change | Paired 95% interval |
|:---|:---|:---|---:|:---|
| Frozen 413, 64 starts | 1 / 126 / 1 | 41 / 76 / 11 | +11.72 pp | +5.86 to +17.97 pp |
| Frozen 413, 64 more starts | 2 / 124 / 2 | 51 / 68 / 9 | +16.41 pp | +10.55 to +22.66 pp |
| Six opponents, 16 starts each | 115 / 71 / 6 | 123 / 61 / 8 | +1.56 pp | −2.08 to +4.95 pp |

Both sides played every start. Only the challenger had the extra move. A win counts as one point and a draw as half. We resample whole starts for each interval. The fixed rule beat its frozen parent. Against the broader panel it gained eight wins against repeated left punches and took two extra losses against the cyclic opponent. The overall difference remains uncertain.

An early version could restart the timer after an unrelated hold. The table uses the corrected rule. The second group of 64 starts was unused before that correction. All three groups stay outside the main league ranking and final test.

## Learning when to step

The [timing learner](../fighter/league/timing.py) uses the same 218 simulator observations as the original selector. After the opening move it can leave the selector alone, wait 0.6 seconds, or approach after 0, 1, 1.6, 2.2 or 2.8 seconds. It cancels the approach when the opponent is closer than 0.60 m ahead or more than 0.35 m to the side. The original selector handles all later decisions.

We replay the same opening with two choices. The training signal is the difference in returns through the end of the bout. Both robots can step in self play. Other opponents include the frozen pilot rule, fixed attacks and earlier controllers. A legacy selector sees the pose and phase of the step with all five skill indicators off.

At update 12 the policy won 42, drew 56 and lost 22 against five practice opponents. It scored 58.3% to the original selector's 61.3%. We kept the original. Every 100 updates we compare on new starts. A candidate must avoid falls and ring exits and have a positive lower bound against both the original and the retained policy. These repeated checks guide development. They use separate starts from the three main runs.

## Timing results

[![The fixed delay and the learned timing policy on the same start](experiments/fighter/league-timing.jpg)](experiments/fighter/league-timing.mp4)

[Watch the comparison](experiments/fighter/league-timing.mp4). On start 365024, red lost 1 to 4 with the fixed delay. Waiting 1 second instead of 1.6 seconds changed the exchange and red won 6 to 0. This is a selected example. The [replay script](../fighter/league/timing_replay.py) checks the actions and score against each saved bout before rendering.

We froze timing update 2300 and played both sides on 64 starts per opponent. A win counts as one point and a draw as half. We resampled starts together across sides and opponents for the paired intervals.

| Opponents | Policy | Wins | Draws | Losses | Score | Ring exits |
|:---|:---|---:|---:|---:|---:|---:|
| Six standard | Double DQN 63 | 509 | 230 | 29 | 81.25% | 0 |
| Six standard | Timing 2300 | 572 | 144 | 52 | 83.85% | 2 |
| Three with footwork | Fixed rule | 39 | 210 | 135 | 37.50% | 0 |
| Three with footwork | Timing 2300 | 78 | 278 | 28 | 56.51% | 0 |

Against the six standard opponents, timing gained 2.60 percentage points with a 95% interval of +0.07 to +5.21. It also lost more often and left the ring twice against repeated kicks. Only the timing policy could step. This comparison changes both the policy and the available moves.

With footwork available to everyone, both contestants faced the fixed rule, timing 1300 and timing 2300. Timing gained 19.01 points with an interval of +12.37 to +25.65. Against the rule alone it won 64, drew 49 and lost 15. Against timing 1300 it won 10, drew 109 and lost 9. Against itself it drew 120 of 128 bouts. These panels are separate from the final league test. [Match records and weights](https://github.com/katari16/robot_fights_rl_lab/tree/state-league-results)

In 21 of the 26 scoreless draws against the rule, the opponent was at least 0.70 m ahead at a decision between 8 and 21 seconds. The [follow up experiment](../fighter/league/followup.py) keeps update 2300 frozen. It offers one more timing choice between 9 and 23 seconds if the robot is level or behind, the opponent is at least 0.70 m ahead and the lateral offset is at most 0.35 m. The first check scored 65.00% against 64.17% for the frozen policy. Its paired interval ran from −5.00 to +7.50 points, so we kept the frozen policy.

To reproduce the two videos or run the [two evaluation panels](../fighter/league/approach_check.py), use the same setup as the self play viewer. The standard comparison reads the saved Double DQN results. The duels and follow up learner also require timing 1300.

```bash
git fetch origin state-league-results
d=fighter/output/state_league
git show FETCH_HEAD:timing1300.npz > "$d/timing/step_001300.npz"
git show FETCH_HEAD:check_doubleq63.json > "$d/check_doubleq63.json"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
fighter/.venv/bin/python -m fighter.league.timing_replay --self-play
fighter/.venv/bin/python -m fighter.league.timing_replay
fighter/.venv/bin/python -m fighter.league.approach_check standard
fighter/.venv/bin/python -m fighter.league.approach_check duels
```

## Practice with footwork

Complete the [GigaBrain setup](fighter.md#run-the-live-demo). From the repository root, fetch the frozen parent, run the recovery checks and start mjswan.

```bash
git fetch origin state-league-results
mkdir -p fighter/output/state_league/paired
git show FETCH_HEAD:paired413.npz > fighter/output/state_league/paired/step_000413.npz
fighter/.venv/bin/python -m fighter.league.footwork pushes
fighter/.venv/bin/python -m fighter.demo --robot boxing_agile --backend mujoco \
  --policy fighter/output/state_league/paired/step_000413.npz \
  --footwork --port 18771 --no-browser --output fighter/output/step-viewer
```

For a remote session run `ssh -N -L 18771:127.0.0.1:18771 hans-dev` on your laptop. Open [the viewer](http://127.0.0.1:18771) and press Reset for a new opening. Use W or the left bumper to step. A and S punch, D kicks and G guards. The second robot uses the fixed delay. To try a promoted timing checkpoint, replace `--footwork` with `--timing path/to/timing.npz` and keep the same parent.

To reproduce the comparisons and video, keep the same setup and run the commands below. The video needs EGL. Each comparison uses 24 CPU workers by default.

```bash
for stage in screen compare confirm panel replication summarize
do
  fighter/.venv/bin/python -m fighter.league.footwork "$stage" || exit 1
done
fighter/.venv/bin/python -m fighter.league.step_replay
```

For a short training run use `fighter/.venv/bin/python -m fighter.league.timing --batches 2`. For the full schedule, create `fighter/output/state_league/timing.enabled` after the recovery checks. The supervisor starts 24 additional CPU workers, resumes from saved batches and stops the timing experiment when the three main runs finish training. To enable the later decision after installing the pinned checkpoints, create `fighter/output/state_league/followup.enabled`. This adds another 24 workers. The same STOP file pauses all five learners.

## Earlier comparisons

[![Original selector and Double DQN against a kicking opponent](experiments/fighter/league-doubleq63.jpg)](experiments/fighter/league-doubleq63.mp4)

[Watch the 30 second comparison](experiments/fighter/league-doubleq63.mp4). The red gloves mark the controlled G1 in each view. On development start 52008, the original selector drew 1 to 1. Double DQN at update 63 won 7 to 5. We chose this bout because it shows changes of skill. The [replay script](../fighter/league/replay.py) checks the actions and result against the saved match before rendering.

## Development progress

Paired update 696 scored 85.1% with 102 wins, 41 draws and one loss in the 144 bout panel. It still drew every match against the other two selected learners. This is the five skill benchmark.

Double DQN at update 63 scored 82.3% over 144 bouts with 98 wins, 41 draws and five losses. It used all five skills and recorded no falls or ring exits. Against repeated kicks it won 19 of 24 bouts. Against repeated left punches it drew all 24. Its overall lead over the fixed left punch was 0.69 percentage points. The paired 95% interval ran from −2.78 to +4.51 points.

The [progress chart](https://github.com/katari16/robot_fights_rl_lab/blob/state-league-results/progress.png) includes every evaluated checkpoint. The score and the share of left punches help distinguish changes in behavior from a return to the fixed baseline.

## Check on new starts

We compared the two frozen development leaders with two simple policies on 64 additional starts, both sides and six opponents. These 768 bouts per selector are separate from the final evaluation after 52 active hours. The [saved results](https://github.com/katari16/robot_fights_rl_lab/tree/9437fca215481ec4bf778b0ce24e8b80dd1e9956) include the weights and opponent breakdown.

| Selector | Wins | Draws | Losses | Score |
|:---|---:|---:|---:|---:|
| Double DQN update 63 | 509 | 230 | 29 | 81.25% |
| Respond to kicks by distance | 494 | 236 | 38 | 79.69% |
| Repeat left punch | 487 | 230 | 51 | 78.39% |
| Paired update 696 | 476 | 249 | 43 | 78.19% |

Double DQN gained 2.86 percentage points over the fixed left punch. The paired 95% interval was +1.24 to +4.56 points. Its largest gain came against repeated kicks. Against the fixed left punch itself, Double DQN won five, drew 118 and lost five.

The order changed when we moved from 12 development starts to these 64 starts. Paired update 696 trailed Double DQN by 3.06 percentage points, with a paired 95% interval from −4.82 to −1.30. The largest differences were against repeated kicks and random actions. We use Double DQN update 63 as the current five skill reference for practice. The main league still follows its original selection protocol.

## First comparison

Each row covers the same 144 MuJoCo bouts. A win is worth one point and a draw is worth half. The final seeds are still reserved.

| Selector | Wins | Draws | Losses | Score | Observed behavior |
|:---|---:|---:|---:|---:|:---|
| Existing selector | 17 | 74 | 53 | 37.5% | Mostly right punches and one kick per bout |
| Repeat right kick | 9 | 77 | 58 | 33.0% | Fixed |
| Repeat right punch | 46 | 46 | 52 | 47.9% | Fixed |
| Repeat left punch | 96 | 43 | 5 | 81.6% | Fixed |
| PPO update 10 | 46 | 46 | 52 | 47.9% | All 1,152 choices were right punches |
| Double DQN update 11 | 89 | 49 | 6 | 78.8% | Used all five skills |
| Paired update 1 | 96 | 43 | 5 | 81.6% | Retained the left punch initialization |

Double DQN scored 48.6% after one update. By update 11 it requested 579 left punches, 205 right punches, 96 kicks, 256 guards and 33 holds. It still trailed the fixed left punch. The paired learner matched that baseline by repeating it.

We checked the referee with 180 additional 12 second bouts at five distances, on both sides, against hold, guard and the opposite punch. The left glove earned 43 points on one side and 40 on the other. The right earned nine on each side, all at 0.55 m. The left glove reached the torso at a wider set of starting distances. The audit checks the glove identity, contact threshold and score count. Run `fighter/.venv/bin/python -m fighter.league.audit` to inspect the events.

## What learns

```mermaid
flowchart LR
    W[Two G1 robots in contact physics] --> S[218 simulation observations per side]
    S --> A[Skill selector]
    S --> B[Frozen opponent]
    A --> C[Own GigaBrain controller]
    B --> D[Rival GigaBrain controller]
    C --> W
    D --> W
    W --> R[Legal contacts and match result]
    R --> T[Update the selector]
    T --> A
```

The [observation](../fighter/league/arena.py) includes joint state, relative pose, link velocities, current skills, phase, score and clock. Both sides see the same instant before either command is applied. These policies require privileged simulator state.

The controller runs at 50 Hz with four physics substeps per tick. The selector can choose hold, guard, left punch, right punch or right kick at 0.2 second boundaries when ready. A committed skill continues until it finishes. The opponent keeps acting meanwhile. The [referee](../fighter/world.py) awards at most one point per strike on qualifying contacts. The reward is the change in point difference plus five times the terminal outcome. A fall or ring exit can decide a bout before the 30 second clock expires.

Three [learners](../fighter/league/learn.py) run concurrently. PPO initializes from the existing selector and learns from fresh matches. Double DQN starts from scratch and reuses up to 32,768 decisions with three decision returns. Both discount by elapsed control ticks. The paired learner begins with the best fixed strike. It repeats a seeded match with one action changed, checks the states match before that choice, then learns which action led to the better remaining return.

Training mixes self play, frozen snapshots, earlier selectors, random actions and fixed strikes. Recent losses increase the probability of facing that fixed opponent again. The cyclic opponent stays outside the training pool. New snapshots become available about every 20 active minutes. Training and evaluation use the same [mode 15 geometry, gloves and motor model](g1_physics.md).

## What changed after the first matches

In the first comparison the three selected learners drew all 48 bouts against each other. In a separate 240 bout check, we replaced one of the first three decisions in a repeated left punch sequence. We tried each of the five choices on eight starts from both sides against the same fixed left punch. No change scored above 50%.

We now [search for openings](../fighter/league/search.py) against a frozen copy of the current leader. Both robots use that same policy once the opening ends. We tested all 25 pairs of skills first. Each later round keeps four finalists, varies them and adds unrelated sequences of up to five moves. A new search can start 30 minutes after the last one finishes.

Each round screens 25 sequences on four starts from both sides. The strongest four get 16 new starts from both sides. A sequence enters the training pool only if it scores above 50%, earns more points than it concedes and finishes without falls or ring exits. We keep up to eight openings and sample this pool for 15% of training matchups when available.

The first promising combination, left punch then right punch, won once and lost four times in the 32 bout check. In the next round, guard, hold, right punch, left punch and hold won eight, drew 17 and lost seven. That earned it a place as a practice opponent. A one win margin gives little evidence of a lasting advantage.

The [trainer](../fighter/league/train.py) also checks the latest development results. If a method uses one action at least 95% of the time and fails to beat the best fixed strike, it increases exploration. PPO raises its entropy bonus, Double DQN raises its minimum probability of a random choice and the paired learner tests more alternatives at the second decision. Normal settings return when either condition clears.

## Testing a response to kicks

Double DQN at update 33 won 16 of 24 development bouts against repeated kicks. The fixed left punch won 14. We tested one possible explanation with a separate [rule](../fighter/league/response.py). At a legal decision, switch to a right punch if the opponent shows a right kick and its pelvis is more than about 0.5 m ahead. Otherwise use a left punch. This uses the opponent's current skill and forward position in the simulator.

We chose the distance on 16 starts against repeated kicks. The rule won 31 of 32 bouts there. On 16 fresh starts it won 22 of 32 against kicks, compared with 18 for the fixed left punch. Across all six opponents the score rose from 76.6% to 78.1%. The paired 95% interval for the difference ran from −0.78 to +4.17 percentage points. The advantage remains uncertain.

The experiment uses separate seeds and leaves the league ranking unchanged. To reproduce it, run `fighter/.venv/bin/python -m fighter.league.response` and then rerun the same command with `--replicate` for 64 new starts per opponent. Add `--compare-leader` in a third run with the published `doubleq63.npz` stored at `fighter/output/state_league/doubleq/step_000063.npz`. Run once more with `--compare-paired` and `paired696.npz` stored at `fighter/output/state_league/paired/step_000696.npz`. Each opponent's results are saved separately so an interrupted comparison can resume. These commands use 48 CPU workers by default. Change the count with `--workers`.

## How to read the results

The development panel uses 12 starts, both sides and six opponents. These are the earlier round 3 selector, a cyclic attacker, a random selector and three repeated strikes. Each start sets separation and motor delays. We use 12 independent seeds, so the 144 outcomes are correlated. Training scores include exploration and changing opponents. Only evaluation scores support comparisons.

The [evaluator](../fighter/league/benchmark.py) retains a candidate above the reference score if fall and ring exit rates each rise by at most one percentage point and points scored stay above 90% of the reference. It keeps the strongest fixed move as a second benchmark. The best development selector also joins the training pool. Repeated selection can overfit this panel.

The three selected learners also face each other. Each pairing plays from both sides on eight development starts and 32 fresh final starts. These matches show which policy beats which. They do not determine checkpoint selection.

After all three runs reach 52 active hours, the evaluator freezes the selection and runs 64 fresh seeds per opponent on both sides, or 768 bouts per selector. A positive result requires positive lower bounds against both benchmarks in 95% paired bootstrap intervals, resampling whole seeds. The final test uses fresh starts against the same opponent types. Periodic mjlab checks use separate seeds and run on CUDA. Final mjlab checks cover 48 bouts per selector. CPU and GPU scores stay separate.

## Run a checkpoint

Complete the [GigaBrain setup](fighter.md#run-the-live-demo). From the repository root, fetch a selector without changing branches. The published files are `doubleq.npz`, `ppo.npz`, `paired.npz`, `left_punch.npz` and the separate rule `response.npz`.

```bash
git fetch origin state-league-results
mkdir -p fighter/output
git show FETCH_HEAD:doubleq63.npz > fighter/output/opponent.npz
fighter/.venv/bin/python -m fighter.demo --robot boxing_agile \
  --backend mujoco --policy fighter/output/opponent.npz
```

The mjswan viewer assigns the selector to robot 2. Use the buttons or gamepad for robot 1. Select `--backend mjlab` for the CUDA simulation. The viewer is continuous practice. Use the evaluator for timed scores.

To reproduce the video above with the frozen checkpoint, use the same fetch and setup. The bundled fixture contains the actions and final scores for both robots. The renderer needs EGL and writes the video under `fighter/output/state_league/`.

```bash
git show FETCH_HEAD:doubleq63.npz > fighter/output/doubleq63.npz
fighter/.venv/bin/python -m fighter.league.replay --checkpoint fighter/output/doubleq63.npz
```

## Training and recovery

The full schedule uses Linux on x86_64, tmux, a CUDA device for checks, 12 CPU rollout workers per learner, 16 for evaluation and 32 during opening searches. MuJoCo runs the parallel training bouts on CPU. The jobs share immutable model weights within each worker pool. No cloud machines are provisioned.

```bash
mkdir -p fighter/output/state_league
curl -fL https://github.com/aptible/supercronic/releases/download/v0.2.52/supercronic-linux-amd64 \
  -o fighter/output/state_league/supercronic
chmod 755 fighter/output/state_league/supercronic
fighter/.venv/bin/python -m fighter.league.manage start
fighter/.venv/bin/python -m fighter.league.manage status
```

The launcher verifies the scheduler digest and starts a user cron process for up to 72 hours. Every three minutes it records progress in `fighter/output/state_league/checks.log` and resumes missing jobs. After 25 minutes without an update it checks the trainer's identity and age before terminating a stalled process group. The next check resumes training. A reboot stops tmux and cron. Run `start` again to continue from local checkpoints.

Every three hours the supervisor records a local progress summary in `fighter/output/state_league/reviews/` once the selected checkpoints and their matches agree. It flags stalled learners, repeated draws, unchanged leaders and stale local publication files. These checks run on the training host even if a remote review cannot connect.

Only completed batches advance the active clock. The final evaluation requires 52 active hours and a saved final selector for each method. An unexpected exit can lose about three minutes of updates. A full restart preserves the optimizer and replay but opponent availability can change.

To pause, create `fighter/output/state_league/STOP`. The current batch can finish. Remove that marker and run `start` to resume. Logs, raw matches, exports and recovery files stay in `fighter/output/state_league/`. The project run opts into hourly results pushes with `start --publish`. This is off by default and restricted to the personal repository. It uses a separate results branch and excludes optimizer states, replay buffers and model downloads.
