# Research for the fighting agent

[Main guide](README.md) · [GigaBrain skills and training](fighter.md)

Reviewed on 6 December 2026. FightLadder is a useful starting point for the league, but recent humanoid boxing work is closer to our control problem. Game engines contribute training and evaluation methods; their game rules do not replace robot contact dynamics.

| Work | What carries over | Boundary |
| --- | --- | --- |
| [FightLadder, ICML 2024](https://proceedings.mlr.press/v235/li24q.html), [code](https://github.com/wenzhe-li/FightLadder) | Historical opponents, league training and reproducible head-to-head evaluation | Street Fighter actions and observations are not robot commands |
| [RoboStriker, January 2026](https://arxiv.org/abs/2601.22517) | Learn motion execution first, then strategic interaction in a constrained action space | Its latent-space neural fictitious self-play requires a motion representation and learning machinery beyond our discrete skill selector |
| [HoloBoxing, October 2026](https://arxiv.org/abs/2610.32909), [code](https://github.com/HorizonRobotics/HoloMotion/tree/master/holoboxing) | Freeze a capable whole-body controller; initialize a compact planner from measured trajectories before task RL | Its 32-dimensional decoder requests future body targets. Our actions choose complete clips. The reported training time excludes controller pretraining, data preparation, evaluation and search |
| [Generalized Fictitious Cross-Play, JMLR 2025](https://jmlr.org/papers/v26/24-1503.html) | Preserve older policies and train counter-policies to expose weaknesses | Its team-game results do not establish convergence for a contact-rich humanoid duel |
| [Territory Paint Wars, April 2026](https://arxiv.org/abs/2604.04983) | Check terminal rewards, winner detection, normalized observations and performance against a fixed random opponent | This is a Unity game experiment. Self-play results can remain apparently balanced while performance against other opponents deteriorates |
| [MARL-BattleGrounds, October 2026](https://arxiv.org/abs/2610.14883) | Evaluate scripted opponents, cross-play and held-out conditions at comparable training budgets | Its JAX game throughput is not a forecast of humanoid physics throughput |

The first local implementation follows a deliberately small experiment. A frozen GigaBrain controller executes each robot's motion. A masked PPO policy requests a qualified skill at 5 Hz. The controller continues at 50 Hz and MuJoCo resolves shared contacts at 200 Hz. Changing skills preserves the robot state and recurrent policy history. Requests during a committed move are rejected until its recovery finishes.

Opponent selection mixes a standing controller, random legal actions and frozen historical snapshots. Snapshots enter the population between training rounds and are selected at episode boundaries. This is population-based opponent sampling, not an implementation of NFSP, PSRO or GFXP. In particular, we do not yet train an average-policy network, solve a population game or train dedicated exploiters.

The referee awards one bounded point for a qualifying hand, foot or shin contact with the opponent's torso or pelvis during a strike. It does not reward larger impact forces or proximity. Sustained falls and leaving the arena end a round. The 30-second clock is a terminal game condition, with the score determining its outcome. Both robots use the same rules; starting sides are randomized.

Before scaling training, compare the untrained selector and every saved snapshot against standing, random and held-out scripted opponents, using the same seeds on both sides. Report wins, draws, losses, contact points, falls and ring exits separately. Preserve the matchup matrix: a single aggregate rating can conceal cyclic strategies. Multiple independent training seeds are required before attributing an improvement to the method.

The next research step is a shorter, contact-trained skill vocabulary with stepping, turning, guarding and recovery. Once those motions work, measured rollouts can initialize a planner, following the useful part of HoloBoxing's approach. A bounded continuous latent action space, as explored by RoboStriker, offers more flexibility later. It also removes some of the explicit guarantees of a small tested action library, so it needs its own qualification and comparison.

Opponent body positions currently come from simulation. GigaBrain itself uses proprioception and a motion command, but the fighter needs opponent awareness. A real match therefore requires a compatible perception and state-estimation interface, with delay and uncertainty tested during training. This implementation is a simulation baseline, not a hardware fighting policy.

## Boxing G1 assets

HoloBoxing also provides a 29-joint mode-15 G1 URDF with separate glove collision meshes. See [the model note](boxing_g1.md) for the pinned source, inspected properties and integration requirements. The current boxing variant uses its glove geometry while preserving GigaBrain's body and actuator dynamics.


## Revised training experiment

The new `boxing_agile` profile uses official mode 15 CAD contact shells and an adaptation of WBC-AGILE's hardware-tested delayed DC motor model. [Geometry and actuator details](g1_physics.md) distinguish deployed upstream methods from our uncalibrated parameter combination.

[PufferLib](https://puffer.ai/docs.html) is useful for the learner and collection infrastructure. The native C/CUDA path in version 5 does not directly wrap our Python/ONNX controller. We pin the official [version 3 branch](https://github.com/PufferAI/PufferLib/tree/3b5c6046bb8b46685d62d151720025507e3418c2) and use its actual PuffeRL learner with masked skill logits and independent mjlab workers. This does not inherit arcade benchmark throughput. On this machine the advantage kernel uses its CPU fallback because the CUDA compiler is absent; the neural learner runs on CUDA.

Opponent sampling now favors opponents with a low recent win/draw score, using `(1 - score_ema)^2 + 0.05`. Every frozen specialist or snapshot retains nonzero probability. This is a small PFSP heuristic, not NFSP or PSRO. The next comparison uses the unchanged transferred actor and each saved update on the same corrected robot profile.

[RoboStriker's August paper](https://arxiv.org/abs/2608.16195) and [code preview](https://github.com/yinkangning0124/RoboStriker-Preview) motivate a bounded latent controller with average-policy training once the skill interface is more capable. [X-Box, November 2026](https://arxiv.org/abs/2611.40488) motivates population counterstrategies and transfer checks across embodiments. Neither result establishes performance for our discrete stationary skills. HoloBoxing's measured-state planner initialization is the nearer next step: collect good physical sequences, shorten the skills, add approach and turning, then compare learned tactics against diverse opponents.
