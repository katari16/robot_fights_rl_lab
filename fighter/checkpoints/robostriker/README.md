# Recorded boxing policies

`league_c_50.pt` is the candidate shown in the motion-supervised diary video, after 4,915,200 environment steps. It is experimental. Its initial 512-bout comparison did not establish a statistically reliable improvement over the release. The original RoboStriker checkpoint remains the reference.

`league_f_400.pt` is the final balance experiment. Its training lineage includes 63,897,600 local steps. On three unused seeds it scored 52.03% against a 50.60% baseline, with a score-difference interval of −0.46 to +3.34 percentage points. It failed the registered acceptance gates and remains experimental. Its independent comparison is recorded in `league_f_400.json`.

After running [setup](../../../docs/robostriker.md), replay it from the repository root:

```bash
OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y OMP_NUM_THREADS=8 \
  fighter/robostriker/.venv/bin/python fighter/robostriker/run.py \
  --checkpoint fighter/checkpoints/robostriker/league_c_50.pt \
  --opponent-checkpoint external/RoboStriker-Preview/logs/rsl_marl/g1_flat_rsl_rl_ppo_stage3/combat/model_3000.pt \
  --opponent-role ego --num-envs 1 --steps 750 --seed 7101 --video \
  --output fighter/output/robostriker/replay-c50
```

The file is byte-identical to the evaluated local checkpoint. Its SHA256 and comparison are in `league_c_50.json`. It includes strategy optimizer state and the reconstructed motion discriminator. Training continuation starts fresh bouts and a fresh historical opponent pool, as documented in the setup guide. GPU physics does not guarantee bitwise-identical replays.

To replay the final experiment, use `league_f_400.pt` in the same command and choose a new output directory. Both published files are byte-identical to their evaluated local checkpoints. To continue training, pass either file to `train.py --checkpoint` with a new output directory and the desired experiment settings.

The checkpoint derives from the authors' MIT-licensed release; its license is preserved alongside this file. This is a simulation experiment, without hardware qualification.
