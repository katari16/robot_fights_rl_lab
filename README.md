# Robot fights RL lab

[Watch Pursuit 12 fight Impact 32](docs/experiments/fighter/native5/counter/pursuit.mp4) · [Self play](docs/experiments/fighter/native5/counter/mirror.mp4) · [Compare defensive reactions](docs/experiments/fighter/native5/counter/evasion.mp4) · [Training and results](docs/g1_counter.md)

[Challenge the trained G1](docs/g1_policy_arena.md) · [Watch a ranked bout](docs/experiments/fighter/native5/challenge/ranked.mp4) · [Download an ONNX challenger](fighter/checkpoints/challenge/revised32.onnx)

[G1 hooks and kicks](docs/native5.md#hooks-and-kicks) · [Experiment diary](docs/experiments/fighter/native5/index.html) · [Measured checkpoints](https://github.com/katari16/robot_fights_rl_lab/tree/native5-results/combat33)

[![Two simulated Unitree G1s exchanging hooks and kicks](docs/experiments/fighter/native5/combat33_revised_mixed_16.jpg)](docs/experiments/fighter/native5/combat33_revised_mixed_16.mp4)

[Watch the 5 to 3 round](docs/experiments/fighter/native5/combat33_revised_mixed_16.mp4) · [Watch both robots kick](docs/experiments/fighter/native5/combat33_revised_4.mp4) · [See the revised strikes individually](docs/experiments/fighter/native5/combat_revised.mp4)

Red scores with a front kick. Blue answers with two hooks. Red ties the score with a side kick and wins with an uppercut and two hooks. Both simulated G1s sample moves from the same PufferLib 5 checkpoint. We selected this uninterrupted 12 second round from update 16 for the variety of strikes. Neither robot crossed the joint tolerance in this round.

The policy can choose 33 actions. In the [original run at 4.2 million player steps](docs/experiments/fighter/native5/combat33_greedy_32.mp4), choosing the most likely action won 47 of 64 bouts against four fixed strategies, with 11 losses and six draws. It favored a left hook followed by a right jab and skipped kicks. The [training notes](docs/native5.md#hooks-and-kicks) compare both modes, the starting distances and the revised motions.

In matched simulation trials the hooks rotated the waist about five times as far as the jabs and transferred 16% more forward impulse on average. Most of the gain came from the left hand.

## Earlier boxing experiment

[![Red and blue G1s boxing under the same policy](docs/experiments/fighter/native5/selfplay_clean_16.jpg)](docs/experiments/fighter/native5/selfplay_clean_16.mp4)

[Watch the full round](docs/experiments/fighter/native5/selfplay_clean_16.mp4) · [Watch the final checkpoint](docs/experiments/fighter/native5/selfplay_clean_32.mp4) · [Review the hand and footwork test](docs/experiments/fighter/native5/approach_repeat.mp4)

Both simulated G1s use the same PufferLib 5 policy. Each sees the fight from its own position and samples a move independently. In this earlier video, red starts 11 punches and blue starts seven. Three legal contacts transfer enough forward impulse to score. Red wins 2 to 1.

After 3,328 self play rounds, the final sampled policy won 23, lost 17 and drew eight against fixed opponents. Both robots attacked repeatedly in all 16 sampled matches against themselves. Always choosing the most likely move still left both robots guarding outside reach in some rounds. The [training notes](docs/native5.md#shared-policy-boxing) show the decisions, complete results and limitations.

The earlier scripted benchmark runs two G1s under GigaBrain control in each of 512 MuJoCo Warp arenas. In [matched trials](docs/native5.md#supermimic-punches), SuperMimic corrections increased mean forward impulse by 26% on the [left punch](docs/experiments/fighter/native5/left_punch.mp4) and 37% on the [right punch](docs/experiments/fighter/native5/right_punch.mp4). Both returned to a stable stance in all 96 trials per arm.

The [first PufferLib 5 policy](docs/experiments/fighter/native5/baseline_step_000016.mp4) never attacked in 128 short tests. A [higher learning rate](docs/experiments/fighter/native5/rate_step_000016.mp4) led to 143 strike attempts and three wins. A fixed right jab still wins more often. The older playable policy remains available below.

[G1 simulation training](docs/state_league.md) · [Current scores and playable checkpoints](https://github.com/katari16/robot_fights_rl_lab/tree/state-league-results)

[![Two G1s using the same learned timing policy in MuJoCo](docs/experiments/fighter/league-selfplay.jpg)](docs/experiments/fighter/league-selfplay.mp4)

[Watch self play](docs/experiments/fighter/league-selfplay.mp4) · [Open the mjswan viewer](docs/state_league.md#watch-self-play) · [Play against the policy](docs/state_league.md#practice-with-footwork) · [Experiment diary](docs/experiments/fighter/index.html)

Both G1s use timing update 2300. Each sees the other robot from its own position and decides independently. We chose this 3 to 4 bout because it shows several scoring exchanges. The same policy drew 120 of 128 mirrored bouts. The [timing comparison](docs/state_league.md#timing-results) shows where it improved and where it still struggles.

[Whole body control under contact](docs/g1_contact.md) · [Watch the balance comparison](docs/experiments/fighter/league-contact.mp4)

[Force on a second G1](docs/g1_specialists.md) · [Compare right punches](docs/experiments/fighter/specialists/punch-paired.mp4) · [Compare kicks](docs/experiments/fighter/specialists/kick-impact.mp4) · [Live training results](https://github.com/katari16/robot_fights_rl_lab/tree/specialist-results)

[Evaluate a G1 controller](docs/controller_eval.md) · [ONNX input and output format](fighter/checkpoints/eval/contract.json) · [Example checkpoint](fighter/checkpoints/eval/student.onnx)

[![Trained G1 skill selector in contact physics](docs/experiments/robostriker/skills/04-selector-final.gif)](docs/experiments/robostriker/skills/04-selector-final.mp4)

[Watch the trained selector](docs/experiments/robostriker/skills/04-selector-final.mp4) · [Experiment diary](docs/experiments/robostriker/skills/index.html) · [Replay and resume the checkpoint](fighter/checkpoints/robostriker/README.md) · [Training guide](docs/robostriker_skills.md)

A categorical RL policy chooses among four frozen reactive skills: baseline, reflected left contact, trained right contact and defence. It chooses at 5 Hz while the selected motor controller reacts at 50 Hz. Training completed 5.01 million decisions, representing 50.14 million control steps, using RoboStriker's released boxing G1 model and actuators in Isaac Lab. Three specialist runs separately completed 88.47 million steps.

On 3,072 independent bouts per policy, the selector scores 51.48%, compared with 50.15% for the released controller and 50.42% for the selected constant skill. The selector-minus-release interval is −0.47 to +3.13 percentage points; falls are 29.04% versus 28.35%. These results do not establish an improvement. The checkpoint remains experimental and the release remains the reference. The diary includes the full replays, architecture, failed attempts, uncertainty intervals and individual bout records.

The [earlier boxing diary](docs/experiments/robostriker/index.html) preserves six continuation experiments with 145 million additional steps and the released baseline video. Paper benchmark parity remains unverified because its comparison checkpoints and benchmark driver are absent from the preview. [Baseline setup](docs/robostriker.md).

The earlier stack places two Unitree G1 mode 15 robots in shared contact physics in mjlab on the GPU, with official CAD contact shells and WBC-AGILE delayed motor dynamics. Frozen GigaBrain controllers execute qualified Kimodo-derived punches, a right kick and guard. A separate RL policy learns which skill to request. mjswan displays that simulation, with keyboard and gamepad controls. [Contact test](docs/experiments/fighter/07-mode15-agile.mp4) · [Earlier diary](docs/experiments/fighter/index.html) · [Geometry and actuators](docs/g1_physics.md).

[Livestream retarget and controller collection](docs/collection.md) adds an optional high guard, a gamepad episode recorder and a verified transition exporter. [Watch the new physics checks](docs/experiments/fighter/collection/index.html). The source is REK’s original livestream, with manual landmarks and explicit reconstruction limits.

```bash
uv sync --project fighter --extra mjlab --locked
uv sync --project simulation --locked
uv run --project fighter --extra mjlab python -m fighter.download
uv run --project fighter --extra mjlab python -m fighter.gloves
uv run --project fighter --extra mjlab python -m fighter.cad
uv run --project fighter --extra mjlab python -m fighter.demo
```

This opens continuous practice in a rectangular RSL arena. The [fighter guide](docs/fighter.md) covers a trained opponent, motion generation, qualification, training and paired evaluation. The [HTML diary](docs/experiments/fighter/index.html) preserves unsuccessful experiments as well as improvements, with short explanations and an architecture diagram.

These are simulation candidates. Broad contact robustness, locomotion, perception and hardware commissioning remain separate work. [League technical guide](docs/README.md) · [Editable source projects](docs/repositories.md) · [Media attribution](docs/assets/README.md).
