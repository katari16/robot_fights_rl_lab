# GigaBrain skills and fighter training

[Main guide](README.md) · [Research](fighter_research.md) · [Experiment diary](fighter_diary.md)

The [G1 fighter baseline](state_league.md) compares PPO, Double DQN and paired action trials in parallel MuJoCo simulations. It uses mjlab for independent GPU checks.

The [contact experiment](g1_contact.md) trains a small part of the whole body controller while the robot interacts with moving and spring mounted pads. It runs in CPU MuJoCo and leaves the league controllers unchanged.

The current controller is **GigaBrain-WBC-0.5**. Kimodo proposes G1 motions, physical evaluation filters them, and a separate PPO policy chooses between the admitted skills. The default demo and new training runs use **mjlab 1.2.0 with MuJoCo Warp 3.5.0 on CUDA**. Both robots occupy the same physical world. Earlier diary runs used CPU MuJoCo. The browser displays their measured states while Python runs the physics and controllers.

![G1 fighter architecture](assets/fighter-architecture.svg)

For operator episodes and the optional livestream guard, see [controller data collection](collection.md).

For username and checkpoint submissions, see [G1 controller evaluation](controller_eval.md). It uses the same skill references and motor model in two parallel trials.

## Run the live demo

From the repository root:

```bash
uv sync --project fighter --extra mjlab --locked
uv sync --project simulation --locked
uv run --project fighter --extra mjlab python -m fighter.download
uv run --project fighter --extra mjlab python -m fighter.gloves
uv run --project fighter --extra mjlab python -m fighter.cad
uv run --project fighter --extra mjlab python -m fighter.demo
```

The first viewer build needs Node packages and internet access. Later runs reuse the browser build. Open the printed local URL if the browser does not open automatically. Buttons request a complete motion; another request is accepted after recovery. Pause freezes simulation time. The default `boxing_agile` profile uses official mode 15 CAD contact shells and WBC-AGILE delayed motors. See [geometry and actuators](g1_physics.md) for the exact adaptation. The default reset is 0.55 m contact practice. The 2.1 m setting is air practice: these stationary skills cannot reach an opponent there. **Run punch and kick test** starts a measured contact sequence. **Show collision geometry** displays the actual contact shapes. The panel reports forces from the running solver. Keyboard A/S/D/G and standard gamepad face buttons control robot 1. `--policy path/to/checkpoint.zip` lets a trained selector control robot 2; its robot variant must match the demo. This is continuous practice with a score that resets on request. No commands are sent to a robot.

A CUDA GPU is required for mjlab. `--backend mujoco` explicitly selects the CPU reference backend. First GPU startup compiles Warp kernels and takes longer. GigaBrain inference runs on CPU and the contact simulation on GPU. The original SB3 trainer uses a CPU learner. The PufferLib path below uses a CUDA learner and multiple independent mjlab arena workers; it does not yet batch all arenas into one GPU physics call. The browser only renders server states; it does not advance a second simulation.

The default profile has a [portable 1,024-decision PuffeRL bundle](../fighter/checkpoints/agile_1024/README.md), including the starting actor, native optimizer state and frozen opponents. Use `--policy fighter/checkpoints/agile_1024/round_03.zip` with the default demo. See the diary for its measured results.

An older experimental upper policy is included at `fighter/checkpoints/mjlab_128/round_00.zip`. Add `--robot boxing --policy fighter/checkpoints/mjlab_128/round_00.zip` to control robot 2 with it. Its 128 mjlab decision samples are a reference run, not a demonstrated improvement. A two-match diagnostic against the cyclic attacker produced two draws; the transferred starting selector drew once and lost once. The transferred starting policy is included beside it for comparisons.

GigaBrain's encoder and decoder are downloaded from the [released G1 checkpoint](https://huggingface.co/open-gigaai/GigaBrain-WBC-0.5/tree/main/checkpoints/unitree_g1_model/exported), pinned to revision `2aba857fc8bb0415aee2433d292c5b7cd8055cdd` and verified by SHA-256. Model weights stay outside Git. The editable sources are [GigaBrain](../external/giga-brain-wbc) and [Kimodo](../external/kimodo), with upstream revisions in each `UPSTREAM.json`.

## Generate and qualify a skill

```bash
SKIP_MOTION_CORRECTION_IN_SETUP=1 uv sync --project fighter/generation --locked
uv run --project fighter/generation python -m fighter.generate \
  --conditioning keyframes --samples 4 \
  --skills left_punch right_punch right_kick left_kick guard
uv run --project fighter --extra mjlab python -m fighter.prepare
uv run --project fighter --extra mjlab python -m fighter.qualify --robot boxing --promote
uv run --project fighter --extra mjlab python -m fighter.qualify \
  --robot boxing_agile --backend mjlab --recheck-library \
  --output fighter/output/mjlab-qualification
uv run --project fighter --extra mjlab python -m fighter.contact_check \
  --robot boxing_agile --separation 0.55 --backend mjlab --output fighter/output/contact-check
```

The default path uses Kimodo's released G1 diffusion model conditioned on sparse poses. Inverse kinematics places the striking limb at a target; Kimodo fills the intervening motion. A smooth residual correction restores the sparse poses after conversion to G1 hinge angles; the original sample, targets and projection setting are retained in provenance. The supplied descriptions are labels, not text prompts in this mode. G1 post-processing is disabled, following Kimodo's G1 path, so its optional motion-correction extension is unnecessary here.

`--conditioning text` uses the [LLM2Vec MNTP adapter](https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp) and supervised adapter. Their base is Meta-Llama-3-8B-Instruct, as recorded in the [adapter configuration](https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp/blob/main/adapter_config.json). The local experiment encountered a 403 for that gated base model. The checked-in skills therefore use pose conditioning. Authenticate through the normal Hugging Face workflow before attempting local text generation; never put tokens in this repository.

Preparation converts the generated 30 Hz poses to 50 Hz, preserves quaternion interpolation and adds entry and recovery. Qualification checks joint ranges, speed, tracking error, balance, effective actuator effort and actual limb reach. Strikes must also score physical contact against a standing opponent while the attacker remains upright. Clean trials and two horizontal 40 N, 0.2 s push trials are recorded separately. These few disturbances do not establish general robustness.

mjlab training additionally requires matching hashes in `fighter/skills/<robot-profile>-mjlab-qualification.json`. Its admission is separate from the CPU baseline. The contact check runs each strike with opponent collisions enabled and disabled, holding commands and starting state constant; it checks forces, penetration and actual opponent displacement.

Only files listed in `fighter/skills/qualification.json` with matching hashes become available actions. Editing a reference requires qualification again. A visually plausible motion can still fail: the diary records ineffective steps and strikes that initially missed the scoring targets.

The current library contains guard, left punch, right punch and right kick, plus hold. Left kick failed qualification. [The boxing model note](boxing_g1.md) explains the glove geometry and separate model validation.

## Train with PufferLib

The earlier experiment uses PuffeRL from pinned PufferLib 3, with four mjlab workers and a CUDA learner. Its Python API can host our existing controller. The [native PufferLib 5 experiment](native5.md) batches both controllers and physics on the GPU. CPU advantage calculation is used when the CUDA compiler is absent.

```bash
uv sync --project fighter --extra mjlab --extra puffer --locked
uv run --project fighter --extra mjlab --extra puffer python -m fighter.puffer \
  --output fighter/output/my_puffer_run \
  --initial fighter/checkpoints/mjlab_128/round_00.zip \
  --robot boxing_agile --envs 4 --updates 4 --batch-size 256 --horizon 16
uv run --project fighter --extra mjlab --extra puffer python -m fighter.evaluate \
  fighter/output/my_puffer_run/initial.zip fighter/output/my_puffer_run/round_03.zip \
  --seeds 3001 3002 3003 --opponents random scripted \
  --output fighter/output/my_puffer_run/evaluation.json
```

This command transfers the specified starting actor into the corrected physics profile, then trains it. It requires the profile's qualification report. Rewards are divided by 32 before upstream reward clipping, preserving terminal outcomes and accumulated contact points. The mask is appended to the actor observation. Frozen opponents update only between matches. Population weights favor opponents the worker loses to, while retaining older policies.

Native learner weights and optimizer state are saved under `native/`. Continue with `--resume-run fighter/output/my_puffer_run --output fighter/output/continued_run` instead of `--initial`. This restores the actor, critic and Adam state; matches and worker sampling restart from the specified seed, so it is not bitwise replay. ZIP files are inference exports for the existing viewer and evaluator; they must not be resumed through the SB3 training command. The first exported actor is the unchanged starting point for the comparison. Each worker writes match logs separately; training returns are not held-out evaluation results.

## Train the selector

```bash
uv run --project fighter --extra mjlab python -m fighter.train \
  --output fighter/output/my_run --robot boxing --backend mjlab --rounds 3 --steps-per-round 4096
uv run --project fighter --extra mjlab python -m fighter.evaluate \
  fighter/output/my_run/initial.zip fighter/output/my_run/round_02.zip \
  --output fighter/output/my_run/evaluation.json \
  --record fighter/output/my_run/rollouts
```

The initial task is close-range exchanges. The selector receives normalized robot state, relative opponent body positions, score, elapsed time and its current skill phase. It chooses at 5 Hz; the two GigaBrain trackers run at 50 Hz with separate recurrent histories; physics runs at 200 Hz. Skill changes rebase the reference without resetting the robot or controller memory.

Training mixes standing, random and historical opponents. Each round saves a frozen snapshot for future episodes. The upper policy learns from bounded contact points and the match outcome, with no reward for requesting a motion or increasing impact force. The low-level checkpoint stays frozen. This is a masked PPO baseline with an opponent population, not a reproduction of FightLadder's full league or RoboStriker's latent-space NFSP.

Contact points require at least 10 N normal force from a hand during a punch, or a foot/shin during a kick, onto the opposing torso or pelvis. The corrected CAD profiles also count the head and torso armor; historical profiles retain their original rule. Each completed skill can earn at most one point. More force earns no extra reward. A sustained fall, ring exit or the 30-second match clock ends the game.

Each run records its physics backend. Evaluation uses the saved backend unless `--backend` explicitly requests a transfer test. CPU and GPU solvers need not produce identical trajectories. The evaluation script pairs seeds and starting sides, includes a cyclic attacker, and compares saved policies directly. Keep the untrained model, failed experiments and evaluation settings. Development seeds used to choose a model are not final held-out evidence; use new seeds for the final comparison. `--resume`, `--anchors`, `--gae-lambda`, `--learning-rate` and `--rollout-steps` support recorded follow-up experiments. Training reward alone is insufficient evidence of improvement. The [research note](fighter_research.md) explains why these choices follow recent humanoid and game-engine work.

## Continue an experiment

Use a new output directory so the previous run stays intact. For decision-event training:

```bash
uv run --project fighter --extra mjlab python -m fighter.train \
  --robot boxing --decision-events --resume path/to/checkpoint.zip \
  --anchors path/to/checkpoint.zip --output fighter/output/continuation \
  --rounds 6 --steps-per-round 256 --rollout-steps 128 \
  --epochs 10 --learning-rate .0003 --gae-lambda .95 --entropy .02
```

This collector advances through a committed move internally. The opponent still chooses at 5 Hz, and both controllers and physics run normally. With gamma 1, the finite match's undiscounted return is preserved. `run.json` distinguishes skill-decision samples from fixed-rate ticks and records physical control ticks; compare physical simulation budgets rather than treating those sample counts as interchangeable.

To rebuild the short HTML diary from its JSON entries:

```bash
uv run --project fighter --extra mjlab python -m fighter.report \
  docs/experiments/fighter/experiments.json \
  --output docs/experiments/fighter/index.html
```

## What remains before hardware

The simulator retains GigaBrain's mode 15 mass properties, gains and armature. The default profile adds AGILE delayed DC motor dynamics with effort and speed limits checked against Unitree's mode 15 URDF. These parameters still need comparison with measured latency, continuous-duty limits and motor behavior on our physical G1s.

The default CAD profiles use tangential friction for robot-to-robot contact. Foot-ground support and explicit self-contact pairs retain the controller's original proxies. The historical `boxing` profile retains normal-only opponent contact. None of these profiles is calibrated to glove padding or measured impact forces.

The current skills are simulation candidates. Broad contact randomization, stepping, turning, perception, latency tests and hardware commissioning remain separate work. The fighter currently receives opponent positions from simulation. The published GigaBrain recovery capability is a useful starting point, but it does not prove that our arena integration will recover from every fall. Match termination and recovery practice also serve different purposes.

Keep the older [scratch-trained tracker](g1_skills.md) as a comparison. New fighter experiments use GigaBrain; SONIC and its LoRA examples remain background material. This code does not yet train a GigaBrain LoRA adapter.
