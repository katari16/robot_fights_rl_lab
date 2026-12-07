# RoboStriker reproduction

[Skill selector training and results](robostriker_skills.md) documents the next experiment: frozen punch specialists with a separate categorical fighting policy.


This experiment starts from the released G1 boxing agent. Its original checkpoint stays fixed as an opponent. Candidate training, development evaluation and final evaluation use separate records. The existing GigaBrain and mjlab experiment remains available.

## Targets

The [August paper](https://arxiv.org/html/2608.16195v1) reports 68.5% offensive landing rate and 82.4% engagement against Naive Self-Play (Latent), and 76.24% wins against that opponent. Its cross-play protocol uses 20 rounds of 4,096 parallel bouts. These figures are reference targets, not our measured results. Matching them requires the same opponent, rules and metric implementation.

The preview contains one Stage 3 checkpoint. It does not include the comparison policies or a complete benchmark driver. It contains average-policy weights, but its playback script uses the best-response actors. Its training script periodically copies the ego actor into its opponent; that is different from the paper's average-strategy algorithm. The checkpoint omits the AMP discriminator and its optimizer. Continuing training therefore requires an explicit reconstruction, not an exact resume of every training state.

## Reproduction contract

* [Upstream source](https://github.com/yinkangning0124/RoboStriker-Preview/tree/52f54137770ff632391dd091e973ceb098ba3f98): `52f54137770ff632391dd091e973ceb098ba3f98`.
* Original checkpoint SHA256: `9f8bb366cdb3fd9d2752d7f7aed67a7391d9ca58aadf361f0f569b35ed54f8bc`.
* Preserve the released robot, implicit actuators, observation ordering, latent prior and decoder for this baseline.
* Use Isaac Sim 5.1 and Isaac Lab 2.3.2 on this machine's Blackwell GPU. The release requests 4.5 and 2.1; this simulator difference prevents a claim of exact reproduction. [Compatibility notes](https://isaac-sim.github.io/IsaacLab/main/source/refs/release_notes.html).
* Replace remote floor and sky textures and follow the fighters with the recording camera. These are rendering changes.
* Save the upstream revision, checkpoint hash, runtime versions, seed and episode settings with every result.

The authors' public Drive files are downloaded into the ignored upstream checkout. Their IDs and SHA256 hashes are in [the asset manifest](../fighter/robostriker/assets.json). They are not republished here.

The dependency file is a complete snapshot of the tested headless environment, installed with `--no-deps`. Isaac Sim 5.1 and Isaac Lab 2.3.2 declare conflicting web-stack pins; the snapshot's newer W&B also conflicts with Isaac Sim's Click pin. `uv pip check` reports these two incompatibilities. Policy inference, local PPO, contact measurements and rendering are tested; the FastAPI server and W&B logging are not used by these scripts.

```mermaid
flowchart LR
    S[Robot and opponent observations] --> N[Frozen normalization]
    N --> A[Trainable strategy actor]
    N --> P[Frozen motion prior]
    A --> Z[Normalize combined 32D latent]
    P --> Z
    Z --> D[Frozen motion decoder]
    D --> J[29 joint targets]
    J --> E[Two G1 robots in contact physics]
    O[Immutable opponent policies] --> E
    E --> S
    E --> M[Contacts, falls and paired evaluation]
    M --> C[Keep or reject candidate]
    R[86 released boxing clips] --> AMP[Reconstructed motion discriminator]
    E --> AMP
    AMP --> PPO[PPO task and motion rewards]
    PPO --> A
```

## Commands

The baseline runs in articulated GPU contact physics. Use its isolated environment:

```bash
bash fighter/robostriker/setup.sh
fighter/robostriker/.venv/bin/python fighter/robostriker/bootstrap.py --verify-only
OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y OMP_NUM_THREADS=8 \
  fighter/robostriker/.venv/bin/python fighter/robostriker/run.py \
  --num-envs 16 --steps 2500 --seed 7101 \
  --output fighter/output/robostriker/baseline
```

Add `--video --num-envs 1` for a recorded physics rollout. The renderer shows the simulated state; it does not play reference poses.

Add `--policy average` to evaluate the released average actors. Each measurement records the selected actor type. The original task uses a pelvis-height fall rule and a contact timeout. The paper instead ends bouts on non-foot ground contact. The local strike detector uses filtered wrist-to-torso forces and an explicit velocity-based attempt definition; its landing rate is not the paper's verified metric implementation.

This reproduction uses the preview's robot and implicit actuators in Isaac Lab. It is separate from the repository's mjlab, GigaBrain and mode 15 AGILE configuration. Transferring this controller into that stack requires another validation experiment.

## Boxing robot geometry

The robot is the authors' `assets/unitree_description/urdf/g1/main.urdf`, SHA256 `45b6c2203ce1ca0f78c16b3040d62515ebd57b48a217369de20cbee593b5d0fc`. It contains 29 revolute joints and 10 fixed joints. Its contact geometry is 28 cylinders and one sphere. The released importer converts the cylinders to capsules; the runtime audit confirms 28 active capsule colliders and one sphere per robot. Each wrist has a cylinder of radius 0.05 m and length 0.05 m before conversion. These are the paper authors' simplified colliders, distinct from the detailed visual meshes.

Each wrist collider is offset 0.075 m along local X and rotated about local Y. The fixed rubber-hand links contain visual geometry but no separate colliders. Their contact therefore comes from the wrist shape, following the released model.

`run.py --video --collision-view --num-envs 1` records copies of the imported collision shapes at the measured link poses. Those display copies have no collision or mass properties. `robot.json` records the source hash, imported collider paths and actual actuator parameters. The original articulation and contact geometry remain active.

## Local training

```bash
OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y OMP_NUM_THREADS=8 \
  fighter/robostriker/.venv/bin/python fighter/robostriker/train.py \
  --num-envs 1024 --iterations 200 --save-every 50 \
  --output fighter/output/robostriker/league-a
```

The local learner restores the strategy actor, critic and Adam state. It freezes the motion prior, decoder and observation statistics. Each bout uses an immutable opponent sampled from the two original actors and historical candidates. PPO updates only the strategy actor, critic and exploration variance. A behavior penalty limits changes from the starting actor. Every run writes checkpoints, configuration, progress and measured bouts.

The preview stores punch history on the environment, shared by both agents. Training isolates that history by robot and clears it on reset. `--filtered-reward --terminal-bonus 5` additionally replaces net-force matching with one reward per measured wrist-to-opponent-torso strike, subtracts the opponent's strikes, and adds a terminal win/loss bonus. These changes are explicit local experiments.

By default, the learner omits AMP. `--amp-weight 0.02` reconstructs a new discriminator from 86 released boxing clips, containing 88,226 adjacent frame pairs. This is the preview configuration's effective style coefficient, 0.2 × 0.1; task reward is multiplied by 0.8. Both reference and simulated features use body-frame root angular velocity, absolute joint position and joint velocity, in previous/current order. Clip and episode boundaries never form a training pair. This corrects the preview's mismatched angular-velocity frame, angle convention and history ordering. Reference statistics stay fixed. A replay buffer supplies previous generated motions, and checkpoints save the new discriminator and its optimizer. Its missing original weights are not recovered.

`--original-weight 0.75` keeps the two original opponents at a combined 75% sampling probability as historical opponents accumulate. `--balance-weight` optionally enables the preview's torso-upright reward; its default remains unchanged. The local learner does not implement NFSP's supervised average strategy or strategy reservoir.

The larger motion-supervised experiment uses:

```bash
OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y OMP_NUM_THREADS=8 \
  fighter/robostriker/.venv/bin/python fighter/robostriker/train.py \
  --num-envs 4096 --iterations 400 --save-every 50 \
  --amp-weight 0.02 --original-weight 0.75 \
  --filtered-reward --terminal-bonus 5 \
  --output fighter/output/robostriker/league-c
```

This schedules 39,321,600 environment steps. Completion and candidate quality are separate checks; the [experiment diary](experiments/robostriker/index.html) records the observed results.

`--checkpoint` starts a new training branch with the saved weights and optimizer; episodes, opponent history and the behavior anchor restart. AMP weights and optimizer continue when present, while negative replay restarts. Local candidates default to their trained ego actor. The original checkpoint defaults to its opponent actor. Nothing overwrites the original artifact.

`--initial-noise-scale` scales the starting latent standard deviation without changing the deterministic strategy. `--entropy-coef 0` removes the incentive to increase exploration variance during fine-tuning. Defaults preserve the earlier experiments. Progress records include latent standard deviation and the starting actor's output magnitude to help diagnose exploration changes.

## Paired evaluation

```bash
OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y OMP_NUM_THREADS=8 \
  fighter/robostriker/.venv/bin/python fighter/robostriker/evaluate.py \
  --batch \
  --checkpoints fighter/output/robostriker/league-a/candidate_00000.pt \
                fighter/output/robostriker/league-a/candidate_00200.pt \
  --seeds 7101 7102 7103 --num-envs 128 \
  --output fighter/output/robostriker/comparison
```

Both sides and both original opponents are evaluated by default. Only the first complete bout from each parallel environment contributes to the comparison. Counting every reset would overrepresent short bouts. The report includes wins, draws, losses, falls, engagement, orientation stability and the local landing measure. A censored bout invalidates a completed comparison. GPU contacts are not bitwise deterministic, even with repeated seeds.

With `--batch`, `--num-envs` applies to each candidate/opponent/seed/side combination. All combinations share one simulation, with initial pose, friction, COM and default-angle perturbations matched within each seed. Observation noise and later pushes are sampled independently. The batch protocol is recorded separately from sequential evaluation.

Large batches reserve at least 64 PhysX contact patches per robot pair. The default buffer overflowed during startup at 6,144 environments; that run was discarded before scoring. The replacement changes allocation capacity only. Native PhysX errors now fail startup or the next simulation step instead of producing an apparently valid result. The actual buffer capacity is recorded in `robot.json`.

`compare.py <evaluation-directory> --baseline <checkpoint>` calculates bootstrap intervals for score and fall-rate differences. It resamples starting environments within seeds, keeping each environment's opponent and side comparisons together. The promotion gate requires a positive score-improvement interval and an upper fall-increase bound no greater than two percentage points. Development seeds select candidates; unused seeds must confirm a promotion.

Use new directories for every run. Raw run directories stay local and ignored by Git. The diary publishes reports, recordings and [the individual evaluation bouts](experiments/robostriker/evaluation-records.zip). Extract that archive and run `compare.py` on an extracted evaluation folder to recompute its confidence intervals; no simulator or checkpoint download is required. The [selection protocol](experiments/robostriker/evaluation-plan.json) was committed before the final development comparison. Explicitly selected experimental checkpoints are kept in `fighter/checkpoints/robostriker` with their status and hashes. Tests for terminal handling, contact attribution, reward-state isolation and frozen weights run with:

```bash
fighter/robostriker/.venv/bin/python -m unittest discover \
  -s fighter/robostriker -p 'test_*.py' -v
```

## Training and evaluation sequence

1. Reproduce the released best-response and average policies. Inspect footage and measure falls and contacts before training.
2. Freeze the original checkpoint, decoder and prior. Train a copy against the release and immutable historical opponents.
3. Keep development seeds separate from final evaluation seeds. Compare both arena sides, record draws and falls, and preserve regressions.
4. Promote a candidate only after paired evaluation shows improvement without worse physical stability. Paper parity remains unverified until the missing benchmark components can be reproduced.

## Population training reference

[X-Box](https://arxiv.org/abs/2611.40488), published on 30 November 2026, extends the hierarchy with policy-space response oracles. It evaluates a population's matchups and uses the resulting payoff matrix to choose training opponents. This offers a later alternative to the local fixed opponent mixture. Its [project page](https://sites.google.com/view/x-box-humanoid) describes the method but does not link a released checkpoint. The current experiments continue to use the verified RoboStriker release.

[HoloBoxing's public tutorial](https://github.com/HorizonRobotics/HoloMotion/tree/master/holoboxing) provides another useful approach: initialize a planner from measured simulation states, predict future body-point targets through a compact decoder, then train against frozen historical opponents. Its standalone training uses MuJoCo and Warp above a fixed HoloMotion controller. The reported seven-minute budget excludes controller pretraining, data preparation, evaluation and search. Its impulse-based scoring and controller interface define a separate benchmark; its results cannot be substituted for this RoboStriker comparison.
