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
| right_punch | 100000 | 100000 | 6 | 6 | 100000 | 1.09 |
| right_kick (retired) |  |  |  |  |  |  |
| entry_left_punch (retired) | 1500 | 1500 | 0 | 0 |  |  |
| impact_left_punch | 154000 | 153500 | 6 | 6 | 138000 | 1.25 |
| assisted_left_punch | 154000 | 153500 | 6 | 6 | 84500 | 2.09 |
| impact_right_punch | 158000 | 158000 | 6 | 6 | 125500 | 1.14 |
| assisted_right_punch | 158000 | 158000 | 6 | 6 | 72500 | 0.77 |
| impact_right_kick | 156000 | 156000 | 2 | 6 |  |  |
| assisted_right_kick | 156000 | 156000 | 6 | 6 | 147500 | 7.79 |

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

**mirror_selector**  16,000 training bouts. Development score 71.4% at step 1000. Per bout the policy delivered 2.47 N·s and received 0.56 N·s. Its 8 hits in 76 attempts averaged 0.45 N·s per attempt. The policy chose 28 × hold, 58 × left punch, 18 × right punch.
