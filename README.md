# Native G1 checkpoints

Each directory pairs measured inference weights with a JSON configuration, source and export digests, and a development report. These are experimental snapshots. Publication does not imply promotion.

Use the [native trainer and setup](https://github.com/katari16/robot_fights_rl_lab/blob/feat/g1-native5/docs/native5.md) and pass a verified file to `fighter.planner.spar` for shared policy boxing or `fighter.planner.evaluate` for the earlier scripted benchmark. Keep the matching JSON beside the weights. The archive excludes optimizer state, simulator state and third party controller weights.

The actors directory contains the project trained SuperMimic residual used by the two punch adapters. See the [contact results and commands](https://github.com/katari16/robot_fights_rl_lab/blob/feat/g1-native5/docs/native5.md#supermimic-punches).
