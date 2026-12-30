# G1 fighter baseline

[Current results and checkpoints](https://github.com/katari16/robot_fights_rl_lab/tree/state-league-results) · [First comparison](https://github.com/katari16/robot_fights_rl_lab/tree/79ec37b68f331e13b54fbc4fe054d125875d8424) · [Simulation setup](fighter.md)

Can a selector beat the best single move? The existing GigaBrain controller stays frozen. Both robots start upright, facing each other at 0.55 to 0.75 m. They have five choices and no walking skill. This measures close range exchanges in simulation. It says little about closing distance across a ring.

[![Original selector and Double DQN against a kicking opponent](experiments/fighter/league-doubleq63.jpg)](experiments/fighter/league-doubleq63.mp4)

[Watch the 30 second comparison](experiments/fighter/league-doubleq63.mp4). The red gloves mark the controlled G1 in each view. On development start 52008, the original selector drew 1 to 1. Double DQN at update 63 won 7 to 5. We chose this bout because it shows changes of skill. The [replay script](../fighter/league/replay.py) checks the actions and result against the saved match before rendering.

## Development progress

Double DQN at update 63 scored 82.3% over 144 bouts with 98 wins, 41 draws and five losses. It used all five skills and recorded no falls or ring exits. Against repeated kicks it won 19 of 24 bouts. Against repeated left punches it drew all 24. Its overall lead over the fixed left punch was 0.69 percentage points. The paired 95% interval ran from −2.78 to +4.51 points.

The [progress chart](https://github.com/katari16/robot_fights_rl_lab/blob/state-league-results/progress.png) includes every evaluated checkpoint. The score and the share of left punches help distinguish changes in behavior from a return to the fixed baseline.

## Check on new starts

We froze update 63 and compared it with two simple policies on 64 additional starts, both sides and six opponents. These 768 bouts per selector are separate from the final evaluation after 52 active hours. The [saved results](https://github.com/katari16/robot_fights_rl_lab/tree/f019198887a1bfa1530e5ec575b038189a534f0d) include the weights and opponent breakdown.

| Selector | Wins | Draws | Losses | Score |
|:---|---:|---:|---:|---:|
| Double DQN update 63 | 509 | 230 | 29 | 81.25% |
| Respond to kicks by distance | 494 | 236 | 38 | 79.69% |
| Repeat left punch | 487 | 230 | 51 | 78.39% |

Double DQN gained 2.86 percentage points over the fixed left punch. The paired 95% interval was +1.24 to +4.56 points. Its largest gain came against repeated kicks. Against the fixed left punch itself, Double DQN won five, drew 118 and lost five. Breaking that stalemate remains an open problem.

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

The three selected learners drew all 48 bouts against each other. In a separate 240 bout check, we replaced one of the first three decisions in a repeated left punch sequence. We tried each of the five choices on eight starts from both sides against the same fixed left punch. No change scored above 50%.

We now [search for openings](../fighter/league/search.py) against a frozen copy of the current leader. Both robots use that same policy once the opening ends. We tested all 25 pairs of skills first. Each later round keeps four finalists, varies them and adds unrelated sequences of up to five moves. A new search can start 30 minutes after the last one finishes.

Each round screens 25 sequences on four starts from both sides. The strongest four get 16 new starts from both sides. A sequence enters the training pool only if it scores above 50%, earns more points than it concedes and finishes without falls or ring exits. We keep up to eight openings and sample this pool for 15% of training matchups when available.

The first promising combination, left punch then right punch, won once and lost four times in the 32 bout check. In the next round, guard, hold, right punch, left punch and hold won eight, drew 17 and lost seven. That earned it a place as a practice opponent. A one win margin gives little evidence of a lasting advantage.

The [trainer](../fighter/league/train.py) also checks the latest development results. If a method uses one action at least 95% of the time and fails to beat the best fixed strike, it increases exploration. PPO raises its entropy bonus, Double DQN raises its minimum probability of a random choice and the paired learner tests more alternatives at the second decision. Normal settings return when either condition clears.

## Testing a response to kicks

Double DQN at update 33 won 16 of 24 development bouts against repeated kicks. The fixed left punch won 14. We tested one possible explanation with a separate [rule](../fighter/league/response.py). At a legal decision, switch to a right punch if the opponent shows a right kick and its pelvis is more than about 0.5 m ahead. Otherwise use a left punch. This uses the opponent's current skill and forward position in the simulator.

We chose the distance on 16 starts against repeated kicks. The rule won 31 of 32 bouts there. On 16 fresh starts it won 22 of 32 against kicks, compared with 18 for the fixed left punch. Across all six opponents the score rose from 76.6% to 78.1%. The paired 95% interval for the difference ran from −0.78 to +4.17 percentage points. The advantage remains uncertain.

The experiment uses separate seeds and leaves the league ranking unchanged. To reproduce it, run `fighter/.venv/bin/python -m fighter.league.response` and then rerun the same command with `--replicate` for 64 new starts per opponent. Add `--compare-leader` in a third run with the original update 63 stored at `fighter/output/state_league/doubleq/step_000063.npz`. These commands use 48 CPU workers by default. Change the count with `--workers`.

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
git show FETCH_HEAD:doubleq.npz > fighter/output/opponent.npz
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

Only completed batches advance the active clock. The final evaluation requires 52 active hours and a saved final selector for each method. An unexpected exit can lose about three minutes of updates. A full restart preserves the optimizer and replay but opponent availability can change.

To pause, create `fighter/output/state_league/STOP`. The current batch can finish. Remove that marker and run `start` to resume. Logs, raw matches, exports and recovery files stay in `fighter/output/state_league/`. The project run opts into hourly results pushes with `start --publish`. This is off by default and restricted to the personal repository. It uses a separate results branch and excludes optimizer states, replay buffers and model downloads.
