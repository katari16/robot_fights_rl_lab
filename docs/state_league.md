# G1 fighter baseline

[Current results and checkpoints](https://github.com/katari16/robot_fights_rl_lab/tree/state-league-results) · [First comparison](https://github.com/katari16/robot_fights_rl_lab/tree/79ec37b68f331e13b54fbc4fe054d125875d8424) · [Simulation setup](fighter.md)

Can a selector beat the best single move? The existing GigaBrain controller stays frozen. Both robots start upright, facing each other at 0.55 to 0.75 m. They have five choices and no walking skill. This measures close range exchanges in simulation. It says little about closing distance across a ring.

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

## How to read the results

The development panel uses 12 starts, both sides and six opponents. These are the earlier round 3 selector, a cyclic attacker, a random selector and three repeated strikes. Each start sets separation and motor delays. We use 12 independent seeds, so the 144 outcomes are correlated. Training scores include exploration and changing opponents. Only evaluation scores support comparisons.

The [evaluator](../fighter/league/benchmark.py) retains a candidate above the reference score if fall and ring exit rates each rise by at most one percentage point and points scored stay above 90% of the reference. It keeps the strongest fixed move as a second benchmark. The best development selector also joins the training pool. Repeated selection can overfit this panel.

The three selected learners also face each other. Each pairing plays from both sides on eight development starts and 32 fresh final starts. These matches show which policy beats which. They do not determine checkpoint selection.

After all three runs reach 52 active hours, the evaluator freezes the selection and runs 64 fresh seeds per opponent on both sides, or 768 bouts per selector. A positive result requires positive lower bounds against both benchmarks in 95% paired bootstrap intervals, resampling whole seeds. The final test uses fresh starts against the same opponent types. Periodic mjlab checks use separate seeds and run on CUDA. Final mjlab checks cover 48 bouts per selector. CPU and GPU scores stay separate.

## Run a checkpoint

Complete the [GigaBrain setup](fighter.md#run-the-live-demo). From the repository root, fetch a selector without changing branches. The published files are `doubleq.npz`, `ppo.npz`, `paired.npz` and `left_punch.npz`.

```bash
git fetch origin state-league-results
mkdir -p fighter/output
git show FETCH_HEAD:doubleq.npz > fighter/output/opponent.npz
fighter/.venv/bin/python -m fighter.demo --robot boxing_agile \
  --backend mujoco --policy fighter/output/opponent.npz
```

The mjswan viewer assigns the selector to robot 2. Use the buttons or gamepad for robot 1. Select `--backend mjlab` for the CUDA simulation. The viewer is continuous practice. Use the evaluator for timed scores.

## Training and recovery

The full schedule uses Linux on x86_64, tmux, a CUDA device for checks, 12 CPU rollout workers per learner and 16 for evaluation. MuJoCo runs the parallel training bouts on CPU. The jobs share immutable model weights within each worker pool. No cloud machines are provisioned.

```bash
mkdir -p fighter/output/state_league
curl -fL https://github.com/aptible/supercronic/releases/download/v0.2.52/supercronic-linux-amd64 \
  -o fighter/output/state_league/supercronic
chmod 755 fighter/output/state_league/supercronic
fighter/.venv/bin/python -m fighter.league.manage start
fighter/.venv/bin/python -m fighter.league.manage status
```

The launcher verifies the scheduler digest and starts a user cron process for up to 72 hours. Cron checks every three minutes and resumes missing jobs. A reboot stops tmux and cron. Run `start` again to continue from local checkpoints. The active clock counts completed training batches. An unexpected exit can lose about three minutes of updates. A full restart preserves the optimizer and replay but opponent availability can change.

To pause, create `fighter/output/state_league/STOP`. The current batch can finish. Remove that marker and run `start` to resume. Logs, raw matches, exports and recovery files stay in `fighter/output/state_league/`. The project run opts into hourly results pushes with `start --publish`. This is off by default and restricted to the personal repository. It uses a separate results branch and excludes optimizer states, replay buffers and model downloads.
