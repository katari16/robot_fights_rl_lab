# G1 contact specialists

[![First PPO evaluation against a scripted opponent](experiments/fighter/specialists/bout-1.jpg)](experiments/fighter/specialists/bout-1.mp4)

[Watch the bout](experiments/fighter/specialists/bout-1.mp4) · [Training results](https://github.com/katari16/robot_fights_rl_lab/tree/specialist-results) · [Experiment diary](experiments/fighter/index.html) · [Source](../fighter/specialists)

The first question was whether the G1 could reach the pad sooner while staying upright. We tried a change that requires no new weights. We shortened the references, kept the GigaBrain control loop at 50 Hz and ran the same physical tests again. Both punches arrived earlier. The kick exposed a tradeoff between time to contact and the impulse transferred to the pad.

## Results on 31 December 2026

Each row compares the original reference with the speed chosen for the first PPO run. Each pair starts in two lanes with the same disturbance, motor delays and pad properties. Times and normal impulses are medians over four successful pad trials. The pass count includes two unloaded trials.

| Movement | Reference speed | Original contact | New contact | Original impulse | New impulse | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Left punch](experiments/fighter/specialists/left_punch_1.50.json) | 1.5× | 1.19 s | 0.77 s | 6.89 N s | 7.21 N s | 6/6 |
| [Right punch](experiments/fighter/specialists/right_punch_1.50.json) | 1.5× | 1.40 s | 0.92 s | 5.43 N s | 5.60 N s | 6/6 |
| [Right kick](experiments/fighter/specialists/right_kick_1.30.json) | 1.3× | 1.78 s | 1.36 s | 18.18 N s | 13.16 N s | 6/6 |

[Watch the punch comparison](experiments/fighter/specialists/right_punch.mp4) · [Watch the kick comparison](experiments/fighter/specialists/right_kick.mp4)

At [1.5× the kick](experiments/fighter/specialists/right_kick_1.50.json) missed the reach threshold on one start. We kept 1.3×. The slower punch tests are available for the [left](experiments/fighter/specialists/left_punch_1.30.json) and [right](experiments/fighter/specialists/right_punch_1.30.json) hands. This small panel guides development. It cannot establish performance on hardware.

PPO update 1 played [14 fixed bouts](experiments/fighter/specialists/bout-1.json) after 16 training bouts. It drew seven and lost seven, with zero falls. In the 2 to 2 draw above it opened with a kick and repeated the right punch four times. Timing alone left a clear problem for the selector.

## How a specialist takes control

```mermaid
flowchart TD
    S[Privileged simulation state] --> P[PPO skill selector]
    P -->|Hold or guard| G[GigaBrain]
    P -->|Selected punch or kick| H[SuperMimic specialist]
    R[Motion reference] --> H
    G --> B[Blend joint targets at 50 Hz]
    H --> B
    B --> A[Delayed G1 actuators]
    A --> W[MuJoCo at 200 Hz]
    W <-->|Contact| D[Spring pad or second robot]
    W --> S
    W -->|Robot observations| G
    W -->|Robot observations| H
    W -->|Stable return or abort| B
```

[SuperMimic’s object branch](https://github.com/lamb97/supermimic_humanoid/tree/4a85658c95390ba90b3b9a9564a25352b24199ab) trains a separate actor, critic and dynamics model for each movement. The [training code](../fighter/specialists/train.py) uses 1,024 parallel mjlab environments per job. A free pad has mass, gravity compensation and damping. Its reference moves 16 cm, but only the simulator moves the pad during a rollout. Random reference starts include the corresponding initial object state. The actor sees robot history, a motion window and relative torso orientation. The dynamics model and critic can use object information during training.

Three runs start from randomized frames of the 1.3× references. A fourth left punch run mixes in [224 GigaBrain stance samples](../fighter/specialists/stances.py) collected under small disturbances. It assigns one third of each reset batch, rounded down, to stance starts. This run uses eager Torch execution. Compare the same number of updates across runs.

During a [handoff](../fighter/specialists/controller.py), GigaBrain continues processing the robot state. The specialist takes control over ten ticks. Near the end of the clip, twelve consecutive stable ticks allow control to return over ten ticks. Excessive tilt, low pelvis height or a timeout triggers an abort. A recovered fall still fails. No handoff resets the physics, motor delay buffer or GigaBrain cache.

The training model uses mjlab's G1 hands and motors. Transfer tests use the [mode 15 boxing G1](g1_physics.md) with gloves, CAD collision shells and delayed AGILE motors in CPU MuJoCo. The 3 to 10 kg spring pad also differs from the training object. These differences are deliberate tests of transfer.

## What qualifies

The [paired evaluation](../fighter/specialists/evaluate.py) integrates normal contact force every 5 ms. Only the requested glove or foot counts. The robot must reach the target, stay upright, return control and settle for the last half second. The [shared checks](../fighter/league/balance_env.py) also constrain tracking error, drift, joint speed, saturation and joint limit excursions.

The first diagnostic run exposed an undefined gradient when the pad matched the reference orientation exactly. We corrected the rotation calculation and tested both quaternion signs. After six optimizer updates the [early policy](experiments/fighter/specialists/early-transfer.json) failed all six trials. [Watch the failed handoff](experiments/fighter/specialists/early-transfer.mp4). The head touched the pad before the robot fell. GigaBrain recovered.

The supervisor retains the first snapshot and every improvement that passes all six trials. It ranks successful candidates by contact time, then tracking error. A separate panel of 24 trials per selected run opens once training finishes. Impulse is a measured diagnostic. A large impact cannot compensate for a failed trial.

The [selector](../fighter/specialists/selector.py) freezes three passing snapshots before training in its own arena. The timing comparison starts independently with GigaBrain. Each PPO update uses 16 bouts of 15 seconds, including side swaps and self play. The 218 simulation inputs, five actions and referee come from the [existing league](state_league.md). The new runs have separate weights and scores. Development checks use seven opponents on both starting sides at update 1 and every 25 updates.

## Reproduce the experiment

From the repository root, complete the [GigaBrain setup](fighter.md#run-the-live-demo), the [league checkpoint setup](state_league.md) and install the pinned [Supercronic binary](state_league.md#training-and-recovery). Use separate Python environments for the controller and trainer. The full schedule needs Linux, tmux, a CUDA GPU and enough memory for concurrent simulations.

```bash
s=fighter/output/specialist
mkdir -p "$s"
git init "$s/upstream"
git -C "$s/upstream" fetch --depth 1 https://github.com/lamb97/supermimic_humanoid.git 4a85658c95390ba90b3b9a9564a25352b24199ab
git -C "$s/upstream" checkout --detach FETCH_HEAD
uv sync --project "$s/upstream" --frozen --no-dev
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=fighter/.venv/bin/python
"$py" -m fighter.specialists.stances
for skill in left_punch right_punch right_kick
do
  "$py" -m fighter.specialists.tempo "$skill"
done
touch "$s/entry.enabled" "$s/selector.enabled" "$s/tempo_selector.enabled"
"$py" -m fighter.specialists.manage start
"$py" -m fighter.specialists.manage status
```

The initial start fixes a 72 hour deadline. Each trainer stops at 320,000 iterations or the deadline, whichever comes first. The per user cron checks every three minutes, starts new evaluations when snapshots arrive and allows three launches without checkpoint progress. If a trainer is silent for 45 minutes it checks the process identity and age before interrupting it. Only the original personal repository has publication enabled. Publication sends aggregate results and checkpoint identifiers. Raw training state stays local.

Create `fighter/output/specialist/STOP` to pause. The shared league STOP file also pauses this experiment. Workers stop at their next checkpoint check or batch boundary. After clearing a pause, use `manage start` again if the supervisor exited. A host restart requires relaunching the supervisor. The deadline stays fixed. Review `checks.log`, the per run logs, `progress.json`, `latest.json` and `best.json` under `fighter/output/specialist`. An absent best file means no candidate has qualified.

## Replay a measurement

The renderer reruns the recorded simulation and checks the measurements before writing video. These commands use the local run files.

```bash
export MUJOCO_GL=egl
fighter/.venv/bin/python -m fighter.specialists.replay right_punch /tmp/punch.mp4 --tempo 1.5 --cases 0
fighter/.venv/bin/python -m fighter.specialists.bout 1 /tmp/bout.mp4 --tempo --match 4
```

Omit `--tempo` to replay a qualified specialist or its selector once those weights exist. Use `--entry` on the left punch replay for the stance experiment. All results here are simulated.
