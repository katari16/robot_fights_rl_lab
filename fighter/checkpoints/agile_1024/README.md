# Mode 15 AGILE selector

This bundle contains the transferred starting actor and four PuffeRL updates: 256, 512, 768 and 1,024 new skill decisions. GigaBrain remains frozen. The robot profile is `boxing_agile`: official mode 15 CAD contact shells, HoloBoxing gloves and AGILE delayed DC motors in mjlab. These are experimental simulation checkpoints.

After the [setup](../../../docs/fighter.md), run the final selector as robot 2:

```bash
uv run --project fighter --extra mjlab python -m fighter.demo \
  --robot boxing_agile --policy fighter/checkpoints/agile_1024/round_03.zip
```

Robot 1 uses the buttons, keyboard or gamepad. `initial.zip` is the starting actor for comparisons; `round_03.zip` is the last update, not a model selected for superior results. The [diary](../../../docs/experiments/fighter/index.html) records the paired evaluation and videos. The final update is not a demonstrated improvement: sampled cyclic-attacker results regressed from 4 wins / 1 draw / 1 loss to 3 / 0 / 3. Keep the starting actor as the reference.

Continue with the saved native weights and Adam state:

```bash
uv sync --project fighter --extra mjlab --extra puffer --locked
uv run --project fighter --extra mjlab --extra puffer python -m fighter.puffer \
  --resume-run fighter/checkpoints/agile_1024 \
  --output fighter/output/agile_continuation \
  --robot boxing_agile --envs 4 --updates 4 --batch-size 256 --horizon 16
```

The opponent manifest uses paths relative to this directory. It includes the original anchors and all four frozen snapshots. Matches, random sequences and per-worker opponent ratings restart; native weights and optimizer moments continue. ZIP files are inference exports and must not be used to resume SB3 training.

`run.json` retains the original training paths, parameters and source hashes, and adds SHA-256 digests for every exported checkpoint. These original paths are provenance, not runtime dependencies of this bundle. The simulation/controller setup downloads are separate. `training-summary.json` reports 118 completed training matches, 1,024 decisions and about 24 minutes of training. The launched process saved its completion record and all checkpoints before exiting 143; the final signal cause was not established. The later worker-close implementation and native continuation were tested separately. Training matches are not evaluation evidence.

The bundled continuation was verified separately: identical starting weights, Adam step 16 → 17, eight additional decisions and exit code 0. [Continuation check](resume-check.json).
