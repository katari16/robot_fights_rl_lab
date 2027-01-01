# G1 strike tracking

[GigaBrain strike speed and full speed replays](g1_strike_speed.md)

[Selected contacts](experiments/fighter/native5/strikes/matched.mp4) · [Kinematic targets and simulated movement](experiments/fighter/native5/strikes/tracking.mp4) · [Knee collision surfaces](experiments/fighter/native5/strikes/knee.mp4)

GigaBrain keeps the robot balanced and handles every walking and turning command. We fit four strike references to the boxing G1. A separate SuperMimic policy learns each strike against a movable pad. In the arena its correction fades in on the striking limb and fades out before the robot returns to guard.

```mermaid
flowchart LR
    A[Recorded G1 motion] --> B[Fit glove or leg path]
    B --> C[Check joint range, speed and support]
    C --> D[SuperMimic in mjlab with a free pad]
    C --> E[GigaBrain tracking]
    F[Footwork and guard] --> E
    D --> G[Bounded limb correction]
    E --> G
    G --> H[Two G1s in MuJoCo Warp]
    H --> I[Impulse, counters, joint limits and recovery]
```

## What changed

We used the [RoboStriker boxing motions](https://drive.google.com/drive/folders/1v2oOB4LaF-yvxH-V9_-2psPvKUg5gAEO?usp=sharing) for the punches and [NVIDIA's right kick example](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic_deploy/reference/example/neutral_kick_R_001__A543) for the leg. These are existing G1 trajectories. The [fitter](../fighter/specialists/retarget.py) uses inverse kinematics to place the boxing glove, ankle or knee. It removes the kick's approach, fixes the support ankle and blends back to guard. The knee uses the chamber of that kick and the support stance from the previous knee skill. Each punch lasts 0.76 s, the kick 1.60 s and the knee 1.66 s at 50 Hz.

The original knee replay shows why counting hits can be misleading. At 0.46 s the right shin touches the other robot's left thigh. By 0.80 s it reaches the pelvis. The scorer credits only the upper 11 cm around the knee joint against legal body targets. The solver also resolves the leg contacts. The recorded forward impulse was 2.10 N·s. The defender moved 18.9 cm at most, including movement before the scored contact.

The [training model](../fighter/specialists/pad_robot.py) now uses the same mode 15 wrist positions, HoloBoxing gloves and convex CAD shells for pad contacts as the arena uses for opponent contacts. The default mjlab wrist origins were 5 mm shorter. A smaller knee pad avoids starting in contact with a glove. Training keeps mjlab's motors, self contacts and floor model. Evaluation runs delayed AGILE motors at 500 Hz. These are simulation results.

## Results

Each column reports mean forward impulse in N·s **per attempt**, including misses. Each test uses 96 starts per skill and controller, with paired seats, randomized gaps, motor delays and headings. Six opponent commands include guard, hold and four punches. The existing right leg command is a side kick. The candidate is a different kick.

| Skill | Existing | Fitted | Half correction | Full correction |
| --- | ---: | ---: | ---: | ---: |
| Left punch | 2.35 | 2.37 | 2.36 | 2.35 |
| Right punch | 2.10 | 2.72 | 2.71 | 2.71 |
| Right kick | 3.38 | 4.37 | 4.43 | 4.44 |
| Right knee | 0.56 | 0.71 | 0.58 | 0.80 |

At [iteration 200](experiments/fighter/native5/strikes/step-200.json), the fitted right punch took ten counters compared with six for the original. The fitted kick passed 91 of 96 motion checks. Full correction raised its hit count from 52 to 53 and reduced passes to 85. The selected contacts video pairs a successful attempt near the median impulse with the original from the same start. The tracking video selects by starting distance and includes misses.

In the [second replay](experiments/fighter/native5/strikes/step-400.mp4) at [iteration 400 on fresh starts](experiments/fighter/native5/strikes/step-400.json), the half correction kick landed 61 times versus 42 for the existing side kick. It exceeded the joint travel tolerance in 21 trials. The full correction knee landed only 9 times versus 15 for the existing knee. The two panels use different starts, so the change between them cannot be attributed to training alone.

No candidate qualified on both panels. The [comparison](../fighter/planner/skill_search.py) checks both robots' recovery, speed, joint travel and saturation, then checks the scoring margin and paired impulse gain. The match controller remains unchanged.

## Reproduce

Use the [arena setup](native5.md) and the [pinned SuperMimic environment](g1_specialists.md). The two Python environments run separately. Under the input directory put the [RoboStriker motion download as described upstream](https://github.com/yinkangning0124/RoboStriker-Preview/tree/52f54137770ff632391dd091e973ceb098ba3f98) and the NVIDIA example in their original paths. The fitter verifies the three files against the [source hashes](experiments/fighter/native5/strikes/references.json). No NVIDIA policy is loaded.

```bash
py=fighter/.venv/bin/python
out=fighter/output/specialist
sm=$out/upstream/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -m fighter.specialists.retarget external
"$sm" -m unittest fighter.tests.test_retarget_pad
"$py" -m fighter.planner.strike_trials "$out/control" --trials 96 --seed 263810
for skill in left_punch right_punch right_kick right_knee
do
  "$sm" -m fighter.specialists.train "$skill" --retargeted --tempo 1 --impact \
    --workers 512 --steps 20000 --interval 200 --hours 8
done
```

The loop runs sequentially. On the development GPU we ran the four commands concurrently. Use a fresh output directory for each evaluation. The evaluator saves the exact actors it used and reuses them if that directory already contains snapshots.

```bash
"$py" -m fighter.planner.strike_trials "$out/review" --trials 96 --seed 731159 --levels 0 0.5 1
MUJOCO_GL=egl "$py" -m fighter.planner.strike_video "$out/video" --folder "$out/review" --level residual_1
MUJOCO_GL=egl "$py" -m fighter.planner.strike_video "$out/video" --folder "$out/review" --level residual_1 --landed
```

For periodic evaluation, run `fighter/.venv/bin/python -m fighter.planner.strike_reviews --hours 8 --stride 2000` alongside training. It checks every two minutes and evaluates after all four trainers cross each threshold. Results stay under `fighter/output/specialist/strike_reviews`. Creating `fighter/output/specialist/STOP` pauses trainers and stops the reviewer at their next checks.
