# G1 simulation results

[Protocol and videos](https://github.com/katari16/robot_fights_rl_lab/blob/feat/g1-skill-fighter/docs/g1_specialists.md) · [Measured history](results.json)

## Contact with a second G1

Means across 12 attempts at three distances, including misses. Forward impulse integrates the first 100 ms of legal contact. The peak is the largest net force in that window. These values come from MuJoCo.

| GigaBrain reference | Hits | Forward impulse in N·s | Mean peak in N |
| --- | ---: | ---: | ---: |
| left_punch | 12 / 12 | 2.60 | 123.2 |
| right_punch | 4 / 12 | 0.70 | 33.8 |
| right_kick | 11 / 12 | 4.96 | 360.1 |
| mirrored_right_punch | 10 / 12 | 2.01 | 119.6 |

## Paired check with fresh motor delays

Each comparison uses 24 starts. The last two columns include only starts where both versions landed a legal strike. The kick comparison uses the assisted specialist at step 1,000.

| Motion | Hits | N·s per attempt | Both landed | Mean peak in N on those hits | Mean N·s on those hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original punch | 8 / 24 | 0.71 | 8 | 106.8 | 2.12 |
| Mirrored punch | 20 / 24 | 2.12 | 8 | 150.7 | 3.46 |
| Original kick | 22 / 24 | 4.78 | 22 | 401.1 | 5.22 |
| Assisted kick | 24 / 24 | 4.76 | 22 | 322.4 | 4.97 |

## SuperMimic development trials

Selection requires six pad and unloaded passes plus stable returns against a second G1. Impulse is measured on the selected checkpoint. Assisted evaluations reuse the corresponding impact weights. Retired experiments keep their history.

| Experiment | Training steps saved | Tested step | Passes | Upright | Selected step | N·s per attempt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| left_punch (retired) | 1000 | 1000 | 0 | 0 |  |  |
| right_punch | 39000 | 39000 | 3 | 6 | 23000 | 0.68 |
| right_kick (retired) |  |  |  |  |  |  |
| entry_left_punch (retired) | 1500 | 1500 | 0 | 0 |  |  |
| impact_left_punch | 61500 | 61500 | 6 | 6 | 43000 | 0.95 |
| assisted_left_punch | 61500 | 61500 | 6 | 6 | 52000 | 1.99 |
| impact_right_punch | 64500 | 64000 | 6 | 6 | 34500 | 0.48 |
| assisted_right_punch | 64500 | 64000 | 6 | 6 | 63500 | 0.75 |
| impact_right_kick | 64000 | 63500 | 2 | 4 |  |  |
| assisted_right_kick | 64000 | 63500 | 6 | 6 | 5000 | 7.15 |

## GigaBrain timing tests

Medians include successful pad trials only. Time starts at the skill request.

| Reference and speed | Passed | Contact time in s | Normal impulse in N s |
| --- | ---: | ---: | ---: |
| left_punch_1.30 | 6 / 6 | 0.91 | 7.01 |
| left_punch_1.50 | 6 / 6 | 0.77 | 7.21 |
| right_kick_1.30 | 6 / 6 | 1.36 | 13.16 |
| right_kick_1.50 | 5 / 6 | 1.18 | 11.07 |
| right_punch_1.30 | 6 / 6 | 1.06 | 5.38 |
| right_punch_1.50 | 6 / 6 | 0.92 | 5.60 |

## Skill selection

Development uses 14 fixed bouts at each checkpoint. The score counts each draw as half a win. Training bouts include self play and use separate seeds.

**selector**  16,000 training bouts. Development score 92.9% at step 1000. Per bout the policy delivered 3.92 N·s and received 3.03 N·s. Its 28 hits in 56 attempts averaged 0.98 N·s per attempt. The policy chose 56 × left punch. A fixed move can reproduce this behavior on these starts.

**tempo_selector**  16,000 training bouts. Development score 78.6% at step 1000. The policy chose 84 × left punch. A fixed move can reproduce this behavior on these starts.

**impact_selector**  16,000 training bouts. Development score 75.0% at step 1000. Per bout the policy delivered 2.07 N·s and received 0.66 N·s. Its 12 hits in 84 attempts averaged 0.34 N·s per attempt. The policy chose 84 × left punch. A fixed move can reproduce this behavior on these starts.

**mirror_selector**  12,512 training bouts. Development score 67.9% at step 775. Per bout the policy delivered 1.34 N·s and received 0.56 N·s. Its 7 hits in 84 attempts averaged 0.22 N·s per attempt. The policy chose 84 × left punch. A fixed move can reproduce this behavior on these starts.
