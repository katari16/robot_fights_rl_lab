# Fighting policy above reactive skills

[Experiment diary](experiments/robostriker/skills/index.html) · [Baseline and setup](robostriker.md)

The strategy now has two stages. First, build reactive contact skills from the released fighter through separate training objectives and a complete controller reflection for the left hand. Then freeze those actors and train a categorical PPO policy that chooses among them and the unchanged released baseline. A selected skill still reacts to the measured state at every control tick. It is not a recorded joint trajectory.

The completed selector run used 50,135,040 control steps. On three unused seeds, it scored 51.48% versus 50.15% for the release over 3,072 bouts each. Its score-difference interval includes zero, and it did not pass the registered gate. The [self-contained checkpoint](../fighter/checkpoints/robostriker/README.md) supports replay and continued upper-policy training. Its four embedded actors remain frozen; the release remains the reference.

![Skill selection architecture](experiments/robostriker/skills/architecture.svg)

The environment uses RoboStriker's released boxing G1 model and actuators in Isaac Lab. Its verified imported collision shapes, self-collision, physics settings and bout rules are retained. The separate GigaBrain/mjlab controller remains available through the [earlier skill interface](fighter.md).

## Train the specialists

Use the isolated runtime from the baseline guide. A specialist run adds a bounded reward for the first measured wrist-to-opponent-torso contact during an attempt. A left or right specialist receives an additional three points for its assigned hand and loses 0.1 for a missed attempt. The defence specialist instead loses three points for a received contact. The existing physical penalties, motion supervision and terminal outcome remain active. Extra force and sustained pushing earn no extra contact reward.

The recorded runs start from C250, an experimental continuation of the released fighter. That parent did not pass the earlier promotion gate. Its use is an initialization choice, not a claim that it is better than the release.

```bash
OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y OMP_NUM_THREADS=8 \
  fighter/robostriker/.venv/bin/python fighter/robostriker/train.py \
  --checkpoint fighter/output/robostriker/league-c/candidate_00250.pt \
  --specialist left --seed 12001 --num-envs 4096 --iterations 300 \
  --initial-noise-scale .35 --entropy-coef 0 --anchor-weight .0002 \
  --filtered-reward --terminal-bonus 10 --balance-weight .5 \
  --original-weight .8 --amp-weight .02 --save-every 100 \
  --output fighter/output/robostriker/my-left-skill
```

This continuation command requires the local C250 artifact. A clean checkout can instead initialize from the published experimental F400 file in `fighter/checkpoints/robostriker/`; that is a different experiment and must use its own recorded comparison. Use `--specialist right` or `--specialist defence` for the other objectives.

## Initialize a left-hand option

The first left-objective continuation mostly retained its parent's right-hand strikes. The next bank uses a complete sagittal reflection of the released actor for its left-hand option. The wrapper swaps matching links and joints, transforms angular and positional observations, and reflects joint targets. It includes the current joint defaults and action scales. Reflection occurs before observation normalization. The original weights and physical model stay unchanged.

The joint map passes forward-kinematics checks against the pinned URDF. In a 64-environment, ten-second diagnostic, the reflected actor produced 92 left contacts and one right contact. This establishes a distinct behaviour; it does not establish improved tournament results.

```bash
fighter/robostriker/.venv/bin/python fighter/robostriker/reflect_checkpoint.py \
  --output fighter/output/my-left-option.pt
```

This selects released role B by default. For a local ordinary candidate, provide `--checkpoint` and `--role ego`. The resulting file can be used as a frozen skill or continued through the flat trainer. Its motion-style features are reflected into the same virtual frame as the controller.

## Train the strategy

`train_options.py` accepts ordinary compatible RoboStriker checkpoints as its frozen skill bank. They must share identical motor controllers and observation normalizers. The first is the fallback skill at reset. The actor sees the native 192 observations and the previously selected skill. A separate critic uses 225 privileged observations plus that skill ID.

```bash
OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y OMP_NUM_THREADS=8 \
  fighter/robostriker/.venv/bin/python fighter/robostriker/train_options.py \
  --skills path/to/baseline.pt path/to/left.pt path/to/right.pt path/to/defence.pt \
  --names baseline left_contact right_contact defence \
  --num-envs 2048 --iterations 150 --rollout-steps 16 --period 10 \
  --seed 13001 --save-every 25 --output fighter/output/robostriker/my-selector
```

The native actor input includes proprioception, the robot's link positions and relative hand-to-torso targets for both fighters. The targets currently come from simulation state. A physical implementation needs estimates of the opponent's torso and hands; encoders and an IMU alone do not provide those observations.

The selector chooses at 5 Hz. The active skill, prior and decoder run at 50 Hz, and physics runs at 200 Hz. Skill switches preserve the physical robot state. Each rollout contains 16 decisions, each spanning ten control ticks. The return includes the terminal reward and excludes rewards after automatic reset. The remaining ticks of that interval use the baseline skill, with a new decision at the next boundary.

The selector receives one point per first contact in a punch attempt, loses one when hit, and receives plus or minus ten for opponent or own falls. A small orientation penalty discourages losing balance. It receives no reward merely for choosing a punch. Both released opponents remain in the population; historical selectors are frozen and added after saves. New matches sample the two latest snapshots; older snapshots finish their already active bouts before retiring. Opponent identity remains fixed within a bout.

The saved checkpoint embeds all skill actors and their hashes. Replaying a trained selector therefore does not require the separate skill training directories. `--resume path/to/candidate.pt` restores the selector, critic and Adam state; the frozen skill bank is restored from the checkpoint, so `--skills` and `--names` may be omitted. Keep the same decision period. Physical episodes, random streams and historical opponents restart.

## Check the result

Use `evaluate.py --batch` and `compare.py` exactly as for ordinary fighter checkpoints. Include the unchanged release, the individual specialists and saved selectors. Test both released opponents and both physical sides. The [registered plan](experiments/robostriker/skills/plan.json) separates development and independent seeds.

Report bout score, falls, engagement, each hand's contact rate and landing accuracy. A label such as `left_contact` describes its training objective; it is not proof of a reliable left-punch button. A high training return is not evidence that the upper policy improved fighting. Keep the release as the baseline unless the paired development and independent comparisons both pass the acceptance gate.

To record a selector, use `run.py --checkpoint path/to/selector.pt --opponent-checkpoint` with the original released checkpoint, `--opponent-role ego --num-envs 1 --steps 750 --seed 7101 --video`, and a fresh output directory. This is a physics rollout of the frozen skill hierarchy. It is not a hardware deployment result.

Add `--fixed-skill left_contact`, `right_contact`, `defence` or `baseline` to inspect one behaviour from the same embedded bank. This overrides the selector for that replay; the chosen actor remains reactive.
