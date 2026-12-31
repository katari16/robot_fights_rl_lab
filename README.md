# G1 simulation results

[Protocol and videos](https://github.com/katari16/robot_fights_rl_lab/blob/feat/g1-skill-fighter/docs/g1_specialists.md) · [Measured history](results.json)

## SuperMimic development trials

Each evaluation includes four spring pad trials and two unloaded trials. A selected checkpoint must pass all six. A blank entry means the measurement is pending.

| Experiment | Training steps saved | Tested step | Passes | Upright | Selected step |
| --- | ---: | ---: | ---: | ---: | ---: |
| left_punch | 1000 | 1000 | 0 | 0 |  |
| right_punch | 4000 | 3000 | 0 | 0 |  |
| right_kick |  |  |  |  |  |
| entry_left_punch | 1500 | 1250 | 0 | 0 |  |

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

**tempo_selector**  2,560 training bouts. Development score 78.6% at step 150.

**selector**  Waiting for a completed evaluation.
