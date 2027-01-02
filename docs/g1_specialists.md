# G1 contact specialists

[Retargeted strikes and SuperMimic contact trials](g1_strike_tracking.md)

[![Both right punches land on the second G1. The overlay shows peak force and forward impulse.](experiments/fighter/specialists/punch-paired.jpg)](experiments/fighter/specialists/punch-paired.mp4)

[Both punches land](experiments/fighter/specialists/punch-paired.mp4) · [Punch against a guard](experiments/fighter/specialists/punch-impact.mp4) · [Kick comparison](experiments/fighter/specialists/kick-impact.mp4) · [Live results](https://github.com/katari16/robot_fights_rl_lab/tree/specialist-results) · [Experiment diary](experiments/fighter/index.html)

## Force on a second G1

In the [kick replay](experiments/fighter/specialists/kick-impact.mp4) the two kicks peak at 472 and 474 N. One makes contact for 10 ms and the other for 45 ms. The second transfers 7.38 N·s forward compared with 2.85 N·s for the first. Peak force alone misses that difference.

We [measure the force on the defender](../fighter/specialists/impact.py) at every 5 ms physics step. The first scoring contact opens a 100 ms window. We sum the world space force vectors from the requested glove, shin or foot against legal target surfaces. Peak force is the largest magnitude of that sum. Forward impulse integrates the component along the horizontal line between the robots at first contact. The window limits credit for prolonged pushing. A miss contributes zero.

These are MuJoCo contact estimates. Solver settings, contact geometry and the 5 ms time step affect peaks. The ground and the defender's controller also act on the robot, so contact impulse alone cannot predict a fall or the change in its velocity. No hardware was tested.

## Paired trials on 31 December 2026

The [first 108 attempts](experiments/fighter/specialists/opponent.json) covered three motions at three playback rates. The right punch failed to reach a guarding opponent. We [mirrored the left punch](../fighter/specialists/mirror.py) by swapping limbs and reflecting the root, roll and yaw. We checked joint positions and velocities and repeated the [pad and opponent trials](experiments/fighter/specialists/mirror.json). Both right punches used the same 1.3× playback rate.

We then froze those two punches and compared the original kick with the [assisted kick at step 1,000](experiments/fighter/specialists/assisted-kick-1000.json). Each version ran against the same GigaBrain defender at 0.55, 0.60 and 0.65 m, with a neutral stance or a guard, both starting sides and two fresh motor delay seeds per condition.

| Motion | Legal hits | Mean peak per attempt | Forward impulse per attempt |
| --- | ---: | ---: | ---: |
| Original right punch | 8/24 | 35.6 N | 0.71 N·s |
| Mirrored right punch | 20/24 | 133.6 N | 2.12 N·s |
| Original right kick | 22/24 | 367.6 N | 4.78 N·s |
| Assisted right kick | 24/24 | 315.4 N | 4.76 N·s |

**How much changed when both punches landed?** On the eight shared hits the mean peak rose from 107 to 151 N and forward impulse from 2.12 to 3.46 N·s. The mirrored punch also landed on twelve more starts. GigaBrain tracked both references. The change came from the motion, without retraining the tracker.

The assisted kick had looked promising on the development panel, with 5.59 N·s per attempt against 4.96. That gain disappeared on the fresh starts. On the 22 shared hits, the original kick averaged 401 N and 5.22 N·s against 322 N and 4.97 N·s for the assisted kick. We kept the original as the reference.

Both robots stayed upright in all 96 runs. The [paired records](experiments/fighter/specialists/replication-1000.json) include every miss. The [resampling calculation](../fighter/specialists/validation.py) keeps both starting sides together. With only two seeds per condition the intervals describe limited variation. The videos show individual development trials. The final evaluation uses separate seeds.

## Earlier timing experiment

Each row compares the original reference with the speed chosen for the first PPO run. Each pair starts in two lanes with the same disturbance, motor delays and pad properties. Times and normal impulses are medians over four successful pad trials. The pass count includes two unloaded trials.

| Movement | Reference speed | Original contact | New contact | Original impulse | New impulse | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Left punch](experiments/fighter/specialists/left_punch_1.50.json) | 1.5× | 1.19 s | 0.77 s | 6.89 N s | 7.21 N s | 6/6 |
| [Right punch](experiments/fighter/specialists/right_punch_1.50.json) | 1.5× | 1.40 s | 0.92 s | 5.43 N s | 5.60 N s | 6/6 |
| [Right kick](experiments/fighter/specialists/right_kick_1.30.json) | 1.3× | 1.78 s | 1.36 s | 18.18 N s | 13.16 N s | 6/6 |

[Watch the punch comparison](experiments/fighter/specialists/right_punch.mp4) · [Watch the kick comparison](experiments/fighter/specialists/right_kick.mp4)

At [1.5× the kick](experiments/fighter/specialists/right_kick_1.50.json) missed the reach threshold on one start. We used 1.3× for the timing comparison. Against a second G1 that kick averaged 0.99 N·s per attempt. The original averaged 4.96 N·s. The other pad tests cover the [left](experiments/fighter/specialists/left_punch_1.30.json) and [right](experiments/fighter/specialists/right_punch_1.30.json) hands.

PPO update 1 played [14 fixed bouts](experiments/fighter/specialists/bout-1.json) after 16 training bouts. It drew seven and lost seven, with zero falls. In this [2 to 2 draw](experiments/fighter/specialists/bout-1.mp4) it opened with a kick and repeated the right punch four times.

## How a specialist takes control

```mermaid
flowchart TD
    S[Privileged simulation state] --> P[PPO skill selector]
    P -->|Stance or reference tracking| G[GigaBrain]
    P -->|Optional punch or kick correction| H[SuperMimic specialist]
    R[Motion reference] --> H
    R --> G
    G --> B[Blend joint targets at 50 Hz]
    H --> B
    B --> A[Delayed G1 actuators]
    A --> W[MuJoCo at 200 Hz]
    W <-->|Contact| D[Spring pad or second robot]
    W -->|Delivered and received impulse| P
    W --> S
    W -->|Robot observations| G
    W -->|Robot observations| H
    W -->|Stable return or abort| B
```

[SuperMimic’s object branch](https://github.com/lamb97/supermimic_humanoid/tree/4a85658c95390ba90b3b9a9564a25352b24199ab) trains a separate actor, critic and dynamics model for each movement. The [training code](../fighter/specialists/train.py) uses 1,024 parallel mjlab environments per job. A free pad has mass, gravity compensation and damping. Its reference moves 16 cm, but only the simulator moves the pad during a rollout. Random reference starts include the corresponding initial object state. The actor sees robot history, a motion window and relative torso orientation. The dynamics model and critic can use object information during training.

Early experiments used randomized frames of the 1.3× references and a separate run with [224 GigaBrain stance samples](../fighter/specialists/stances.py). Several runs produced nonfinite actions. The three new runs use the original references and [bounded joint corrections](../fighter/specialists/residual.py). The training reward includes a small estimate of pad momentum gain near the requested limb, corrected for damping. Only measured robot contacts count in the opponent tests.

At iteration 500 the full specialist took over all joints and failed all 18 pad and unloaded tests. We evaluated the same three checkpoints with GigaBrain tracking the motion and applied 35% of the learned correction to the requested limb. This experimental blend passed [18 of 18 checks](experiments/fighter/specialists/handoffs.json) and stayed stable in 36 of 36 opponent trials. Each pair of evaluations shares one GPU trainer.

During a [handoff](../fighter/specialists/controller.py), GigaBrain continues processing the robot state. The specialist takes control over ten ticks. Near the end of the clip, twelve consecutive stable ticks allow control to return over ten ticks. Excessive tilt, low pelvis height or a timeout triggers an abort. A recovered fall still fails. No handoff resets the physics, motor delay buffer or GigaBrain cache.

The training model uses mjlab's G1 hands and motors. Transfer tests use the [mode 15 boxing G1](g1_physics.md) with gloves, CAD collision shells and delayed AGILE motors in CPU MuJoCo. The 3 to 10 kg spring pad also differs from the training object. These differences are deliberate tests of transfer.

## What qualifies

The [paired evaluation](../fighter/specialists/evaluate.py) integrates normal contact force every 5 ms. Only the requested glove or foot counts. The robot must reach the target, stay upright, return control and settle for the last half second. The [shared checks](../fighter/league/balance_env.py) also constrain tracking error, drift, joint speed, saturation and joint limit excursions.

The first diagnostic run exposed an undefined gradient when the pad matched the reference orientation exactly. We corrected the rotation calculation and tested both quaternion signs. After six optimizer updates the [early policy](experiments/fighter/specialists/early-transfer.json) failed all six trials. [Watch the failed handoff](experiments/fighter/specialists/early-transfer.mp4). The head touched the pad before the robot fell. GigaBrain recovered.

The supervisor retains the first snapshot and each qualifying improvement. A candidate needs four pad passes, two unloaded passes and stable returns in all twelve opponent trials. We rank by mean forward impulse per attempt, breaking ties by hit count and tracking error. Each selected specialist gets 24 separate pad and unloaded trials and 24 opponent trials after training.

The [PPO selector](../fighter/specialists/selector.py) uses the [league's](state_league.md) 218 simulation inputs, five actions and referee. Three experiments freeze different skills for both players. One uses GigaBrain references selected by impulse, one substitutes the mirrored right punch, and one uses the three qualifying assisted checkpoints from iteration 500. The earlier timing experiment runs separately.

Each strike earns `tanh(max(0, forward impulse) / 5)`. We subtract the opponent's equivalent reward, include the match outcome and penalize falling or leaving the ring. The bounded reward limits the influence of a single large impulse. Each update uses 16 bouts of up to 15 seconds with side swaps and self play. We check seven opponents on both starting sides at update 1 and every 25 updates. All three new selectors were winless at update 1. A better punch still needs a policy that chooses when to use it.

## PPO after 400 training bouts

| Library | Wins | Draws | Losses | Forward impulse delivered per bout | Received per bout |
| --- | ---: | ---: | ---: | ---: | ---: |
| [GigaBrain references selected by impulse](experiments/fighter/specialists/impact-25.json) | 8 | 5 | 1 | 2.07 N·s | 0.66 N·s |
| [Assisted specialists](experiments/fighter/specialists/assisted-25.json) | 12 | 2 | 0 | 3.92 N·s | 3.03 N·s |

Both selectors chose the left punch every time on the 14 development bouts. Each opponent used the same skill library as its challenger, so changing libraries also changed the opposition. These results tell us how a repeated left punch performed in each setting. They do not establish an advantage from state dependent decisions.

In the [assisted replay](experiments/fighter/specialists/assisted-25.mp4), red won 3 to 2 on points while receiving 7.87 N·s and delivering 4.93 N·s. In the [GigaBrain replay](experiments/fighter/specialists/impact-25.mp4), blue won 4 to 2 and delivered 9.18 N·s. Both videos show cumulative forward impulse and the highest recorded peak for each player.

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
for skill in left_punch right_punch right_kick
do
  "$py" -m fighter.specialists.tempo "$skill"
  mkdir -p "$s/$skill"
  touch "$s/$skill/retired"
done
"$py" -m fighter.specialists.impact
"$py" -m fighter.specialists.mirror
touch "$s/impact.enabled" "$s/assisted.enabled" "$s/selector.enabled"
touch "$s/impact_selector.enabled" "$s/mirror_selector.enabled"
"$py" -m fighter.specialists.manage start
"$py" -m fighter.specialists.manage status
```

Use a fresh output directory for this recipe. The `retired` files skip the three earlier unbounded training runs. To include the earlier timing control, create `$s/tempo_selector.enabled`. The two opponent benchmarks run on CPU. Reduce `--workers` on smaller machines.

The initial start fixes a 72 hour deadline. Each trainer stops at 320,000 iterations or the deadline, whichever comes first. The per user cron checks every three minutes, starts new evaluations when snapshots arrive and allows three launches without checkpoint progress. If a trainer is silent for 45 minutes it checks the process identity and age before interrupting it. Only the original personal repository has publication enabled. Publication sends aggregate results and checkpoint identifiers. Raw training state stays local.

Create `fighter/output/specialist/STOP` to pause. The shared league STOP file also pauses this experiment. Workers stop at their next checkpoint check or batch boundary. After clearing a pause, use `manage start` again if the supervisor exited. A host restart requires relaunching the supervisor. The deadline stays fixed. Review `checks.log`, the per run logs, `progress.json`, `latest.json` and `best.json` under `fighter/output/specialist`. An absent best file means no candidate has qualified.

## Replay a measurement

The renderer reruns the recorded simulation and checks the measurements before writing video. These commands use the local run files.

```bash
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=fighter/.venv/bin/python
"$py" -m fighter.specialists.impact_replay /tmp/punch.mp4 --punch --both-land
"$py" -m fighter.specialists.impact_replay /tmp/guard.mp4 --punch
"$py" -m fighter.specialists.impact_replay /tmp/kick.mp4
"$py" -m fighter.specialists.bout 1 /tmp/bout.mp4 --mirror --match 4
"$py" -m fighter.specialists.bout 25 /tmp/assisted-bout.mp4 --match 0
"$py" -m fighter.specialists.bout 25 /tmp/impact-bout.mp4 --impact --match 11
```

The first three replays use the local benchmark JSON files. The bout needs the saved PPO weights for the selected update. Use `--impact` for the original reference library selected by impulse, `--tempo` for the timing control, or omit the flag for the frozen specialists.

The following commands require the local assisted kick snapshot at step 1,000. The paired check writes its results once and refuses to overwrite an existing report. A fresh training run can select a different snapshot.

```bash
"$py" -m fighter.specialists.replay right_kick /tmp/assisted.mp4 --assisted --step 1000 --cases 0
"$py" -m fighter.specialists.validation
```
