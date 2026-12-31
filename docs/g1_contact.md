# Whole body control under contact

[![Two views of the G1 responding to the same incoming pad](experiments/fighter/league-contact.jpg)](experiments/fighter/league-contact.mp4)

[Watch the 17 second comparison](experiments/fighter/league-contact.mp4) · [Current training results](https://github.com/katari16/robot_fights_rl_lab/tree/state-league-results#whole-body-control-under-contact)

A G1 can follow a reference in the air and still lose balance when its glove meets resistance. We give it one motion to finish, let MuJoCo resolve the contact and train a small controller to correct the motion as it happens. GigaBrain supplies the original targets. The correction learns from physical rollouts. The main [self play league](state_league.md) keeps the original GigaBrain weights and motor commands.

## What changes during a movement

```mermaid
flowchart LR
    R[Requested motion] --> G[Frozen GigaBrain]
    G --> A[Add joint corrections]
    A --> M[Delayed G1 motors]
    M --> P[MuJoCo at 200 Hz]
    O[Moving or spring mounted pad] <--> P
    P -->|Robot state| G
    P -->|Pelvis tilt and angular velocity| C[Learned balance correction at 50 Hz]
    C --> A
    P -->|Contact, tracking and recovery| T[Training cost]
    T -.->|Update after trials| C
```

The [correction](../fighter/league/balance_env.py) has 18 learned weights. Each axis uses current tilt, smoothed tilt and angular velocity. It can change hip, ankle and waist roll and pitch by at most 0.085, 0.065 and 0.095 radians respectively. The arms follow the original policy. The correction has no access to the pad position, force, launch time or opponent state.

The [trainer](../fighter/league/balance.py) tries opposite changes to the weights under the same conditions. It favors the change with lower cost. The cost penalizes loss of balance, missed contacts, incomplete motions, tracking error, drift and excessive motor demand. It gives no extra credit for higher force.

## Contact tests

Each trial lasts 5.8 seconds. We use the [mode 15 G1](g1_physics.md) with gloves, CAD collision geometry and delayed AGILE motors in CPU MuJoCo. All five skills use the same reference files as the league.

| Test | What happens | What we check |
|:---|:---|:---|
| Incoming pad | A pad on a rail coasts into the G1 from the front, back or either side. It can rebound. | Contact occurs during a hold, guard, punch or kick. |
| Spring pad | A pad starts at rest. A spring and damper resist motion and return it toward its starting point. | The requested glove or right foot touches the pad during its reference. |
| Unloaded | The pad stays four metres away. | The G1 completes the requested motion without pad contact. |

We vary pad mass, friction, height, offset, arrival time and motor delay. The simulator records contact at every 5 ms step. A contact needs over 0.1 N s of accumulated normal impulse. A pass also requires the usual [limb reach checks](../fighter/skill_eval.py), continuous balance, joint and speed limits within the [test tolerances](../fighter/league/balance_env.py), less than 0.90 m final displacement and a steady last half second. During that half second the pelvis must stay above 0.68 m, tilt below 12° and horizontal speed below 0.35 m/s.

We run each controller in its own simulation. Both use both lanes, with identical starts and delays. In an early test, swapping the controller in a neighboring lane changed the baseline displacement by 1.4 cm through the shared numerical solver. We discarded that comparison. Confidence intervals resample complete starts, keeping both lanes together.

## First results

Update 23 trained on 736 trials. It passed 110 of 128 loaded development trials. GigaBrain passed 108. We froze update 23 and evaluated it on 96 new loaded starts and 15 new unloaded starts. Each start appears twice.

| Fresh cases | GigaBrain | With correction |
|:---|---:|---:|
| Incoming pad passes | 78 / 120 | 79 / 120 |
| Spring pad passes | 72 / 72 | 72 / 72 |
| Unloaded passes | 30 / 30 | 30 / 30 |
| Stayed upright under contact | 190 / 192 | 192 / 192 |
| Settled under contact | 191 / 192 | 190 / 192 |
| Mean peak tilt under contact | 10.38° | 8.88° |

The G1 tilted less. The improvement in the overall pass rate was uncertain at +0.52 percentage points with a paired 95% interval from −3.13 to +4.17 points. All 41 failures with the correction exceeded the 0.90 m displacement limit. The spring pad was easy for both controllers. These results cover a limited range of simulated contacts.

The video shows three selected development starts. In the first the correction kept the pelvis above the balance threshold and reduced displacement from 0.68 to 0.22 m. In the second both controllers completed the spring pad test. In the third the correction increased displacement from 0.899 to 0.967 m and failed. The camera follows the pelvis. The [renderer](../fighter/league/balance_replay.py) repeats each trial and checks its measurements against the saved record.

## Does contact during training help?

We [repeated the first 23 updates](../fighter/league/balance_ablation.py) with the pads parked. The random perturbations, motions, starts and delays were identical. The control learned from 736 trials without pad contact. Both controllers then faced the same 96 new loaded starts in both lanes.

| Training | Loaded passes | Settled | Mean peak tilt |
|:---|---:|---:|---:|
| Original GigaBrain | 150 / 192 | 191 / 192 | 10.38° |
| Correction trained in free space | 150 / 192 | 188 / 192 | 9.08° |
| Correction trained with contact | 151 / 192 | 190 / 192 | 8.88° |

Most of the tilt reduction also appeared after training in free space. Adding contact changed the pass rate by +0.52 percentage points with a paired 95% interval from −2.60 to +3.65 points. We cannot yet attribute a recovery improvement to contact training. The next comparison should test whether the controller can arrest drift with a recovery step.

[Development record](https://github.com/katari16/robot_fights_rl_lab/blob/state-league-results/balance_replication_source.json) · [Fresh starts](https://github.com/katari16/robot_fights_rl_lab/blob/state-league-results/balance_replication.json) · [Free space control](https://github.com/katari16/robot_fights_rl_lab/blob/state-league-results/balance_ablation.json)

## Contact with another G1

The [transfer test](../fighter/league/balance_transfer.py) pairs each of the five requests with a fixed left punch, right punch or right kick from a second G1. We run three starts per pairing from both sides with new motor delays. Each robot receives one command and follows it for 5.8 seconds. There is no match scoring.

Both controllers made contact in 84 of 90 exchanges. Both completed the requested motion, stayed upright and settled in all 90. Mean peak tilt was 7.33° with GigaBrain and 7.28° with the correction. These exchanges were too easy to establish a recovery advantage. [Individual exchanges](https://github.com/katari16/robot_fights_rl_lab/blob/state-league-results/balance_transfer.json)

## Related implementations

The [SuperMimic G1 object branch](https://github.com/lamb97/supermimic_humanoid/tree/object) includes a moving box in the world model and critic and learns from OmniRetarget carry, push and kick data. It is the relevant starting point for retraining a full tracker on object trajectories. [ResMimic](https://arxiv.org/abs/2510.05070) and its [training code](https://github.com/amazon-far/ResMimic) show how to learn corrections on top of a general tracker. This experiment uses a simpler feedback controller and the released GigaBrain ONNX models. It has no learned world model, payload carrying or stair training.

## Reproduce the comparison

Complete the [GigaBrain setup](fighter.md#run-the-live-demo). From the repository root, fetch the exact development record used for the replay. The results branch contains the weights and measurements.

```bash
set -e
git fetch origin state-league-results
d=fighter/output/state_league
mkdir -p "$d"
git show FETCH_HEAD:balance_replication_source.json > "$d/contact23.json"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
fighter/.venv/bin/python -m fighter.league.balance_replay \
  "$d/contact23.json" "$d/contact23.mp4" 1200000140 1200000025 1200000130
```

Run the following in a fresh checkout for a bounded training run. The first command trains a local controller. The remaining commands test the published update 23. The two comparisons use separate seeds from the reserved final test.

```bash
fighter/.venv/bin/python -m fighter.league.balance --batches 23
fighter/.venv/bin/python -m fighter.league.balance --replicate "$d/contact23.json"
fighter/.venv/bin/python -m fighter.league.balance_ablation "$d/balance/replication.json"
fighter/.venv/bin/python -m fighter.league.balance_transfer "$d/contact23.json"
```

The trainer resumes from `$d/balance/status.json` and `--batches` counts additional updates. To opt in on an existing [supervised league](state_league.md#training-and-recovery), create `$d/balance.enabled`. The supervisor checks progress every three minutes. The contact run ends when the three main runs finish. Only a controller that passes the development checks reaches the reserved cases. The supervisor never switches the league to an experimental controller.
