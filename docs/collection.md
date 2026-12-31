# Livestream motions and controller data

[Experiment diary](experiments/fighter/collection/index.html) · [Fighter setup](fighter.md) · [Source catalog](../fighter/video/sources.json)

The first result is a partial high guard retarget from the original [REK1 livestream archive](https://x.com/i/broadcasts/1BRJjgmNPlvxw). It uses three reviewed upper-body poses from a continuous exchange. Both G1s execute it through GigaBrain in contact physics. It passes one clean and two 40 N disturbance trials on both CPU MuJoCo and mjlab, with delayed motors. This establishes a small simulation check, not defensive effectiveness or hardware readiness.

![Measured guard and recovery](experiments/fighter/collection/guard.gif)

The depth, camera and support stance are uncertain. We fit manually estimated shoulder, hip, elbow and wrist landmarks to the G1 using bounded inverse kinematics. The legs, base, wrist orientation, entry and recovery are authored. Source locomotion is not reconstructed. The [annotations](../fighter/video/rek1_guard.json), [fit report](../fighter/video/candidates/guard_livestream.json) and separate CPU/GPU qualification reports preserve those distinctions. A small pixel error cannot establish the true 3D pose.

## Collect a bout

Complete the downloads in the [fighter setup](fighter.md), then run from the repository root:

```bash
uv run --project fighter --extra mjlab python -m fighter.demo \
  --robot boxing_agile --backend mjlab --port 18769 \
  --policy fighter/checkpoints/agile_1024/initial.zip \
  --livestream-guard --no-browser
```

Open <http://127.0.0.1:18769>. For a remote machine, forward the same local port before opening the page:

```bash
ssh -L 18769:127.0.0.1:18769 USER@GPU_HOST
```

The gamepad connects to your browser. The simulation server remains on localhost; no public port is needed. Click the page and press a controller button to activate the browser Gamepad API. Select **Gamepad** or **Keyboard and buttons**, then **Record new episode**. Each episode resets the arena. Only robot 1 accepts operator commands during collection.

| Gamepad position | Keyboard | Skill |
| --- | --- | --- |
| Bottom face button | A | Left punch |
| Right face button | S | Right punch |
| Left face button | D | Right kick |
| Top face button | G | Original guard |
| Right bumper | H | Livestream guard, when enabled |

Press once and allow the move to recover. Requests during a move are recorded as rejected. The opponent is the earlier GigaBrain skill selector, with its original five actions and observation contract. The optional guard adds a sixth operator action; it does not change that checkpoint. The separate [RoboStriker fighter](robostriker_skills.md) uses Isaac Lab and a different action space. This collector does not yet adapt its records to that controller.

**Finish**, loss of focus, controller disconnect, reset or pause closes the episode. A missing heartbeat pauses collection within three wall-clock seconds. A fall ends the bout after ten consecutive control ticks below the upright threshold. The default limit is 30 simulated seconds; `--episode-seconds` accepts 1–300. This disconnect handling is for simulation collection. It is not a hardware safety system.

## Use the recordings

Episodes are saved under `fighter/output/captures/`. They contain:

* `metadata.json`: input source, session ID, robot, ordered skills, controller and clip hashes, opponent checkpoint, model fingerprint and actuator delays.
* `events.jsonl`: accepted and rejected requests, pre-command observations and action masks, raw gamepad input, contacts and the terminal reason.
* `trajectory.npz`: 50 Hz measured states and observations, requested joint targets, decoder outputs and four 200 Hz motor torque samples per control step. There are N actions and N+1 states.
* `summary.json`: hashes and episode outcome. An interrupted write without this file is incomplete and is not exported.

Dense trajectories are finalized when the episode closes; only events stream to disk during recording. A process kill can therefore lose the unfinished trajectory. Observations include privileged simulated opponent and root state. The saved reward is a contact-score increment, not a learned adversarial reward.

```bash
uv run --project fighter python -m fighter.capture fighter/output/captures/EPISODE \
  --replay /tmp/operator-replay.npz
uv run --project fighter python -m fighter.render /tmp/operator-replay.npz \
  --output /tmp/operator-replay.mp4
uv run --project fighter python -m fighter.dataset \
  fighter/output/captures fighter/output/human-dataset
```

The exporter defaults to human records and assigns each entire server session to one split. Start a new server session when changing operator or collection session. Test fixtures require `--include-scripted`; the published demonstration is explicitly `scripted_test`. We have not collected human demonstrations yet. Group episodes by robot, skill order and clip hashes before batching. `decision_*` arrays contain actual accepted choices; `active_skill` is an executing skill, not a new choice at every frame. For later adversarial imitation, begin with state-transition discrimination and validate on held-out operators and sessions. No such discriminator is trained here.

## Reproduce the video retarget

The catalog uses REK's original X livestream archives, including [REK0](https://x.com/i/broadcasts/1gqxvrWdMEQxB), [REK1](https://x.com/i/broadcasts/1BRJjgmNPlvxw) and [REK2](https://x.com/i/broadcasts/1dKrPrlNvvnJX). YouTube clips are excluded. Downloads are bounded to at most 120 seconds and stored in an ignored analysis cache. Source footage is not committed.

```bash
uv run --project fighter --extra video python -m fighter.video_sources rek1-guard
uv run --project fighter python -m fighter.retarget_video \
  fighter/video/rek1_guard.json \
  fighter/output/video-sources/rek1-live-exchange.mp4
uv run --project fighter --extra mjlab python -m fighter.qualify \
  --candidates fighter/output/livestream-candidates \
  --output fighter/output/livestream-check --robot boxing_agile --backend mjlab
```

The annotation is bound to the exact downloaded clip hash. HLS section boundaries are approximate; if a new download differs, review the frames and timestamps before refitting. The committed candidate can be loaded without downloading the source video. The optional skill loader verifies its candidate and qualification file hashes. It is separate from the default trained skill library.

The [Mortal Kombat reference](https://gifdb.com/gif/mortal-kombat-game-gameplay-ti3iu6f8addxfssi.html) was reviewed and rejected as tracking data: it is 250 × 141 pixels with nine frames, around 4 Hz, including airborne and knockback motion. It remains a reference for move ideas. We have not generated a Mortal Kombat skill or run FlowHMR/GVHMR on it. A useful next source needs continuous, visible joints through preparation, strike and recovery; reconstruction must then pass joint, speed, motor torque, balance and contact tests.
