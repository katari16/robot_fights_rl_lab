# G1 simulation results

Frozen GigaBrain controllers in contact physics. Each learner targets 52 active hours. Scores count one point per win and half a point per draw.

[Training and evaluation protocol](https://github.com/katari16/robot_fights_rl_lab/blob/feat/g1-skill-fighter/docs/state_league.md)

| Method | Active hours | Training bouts | Skill choices |
|:---|---:|---:|---:|
| ppo | 2.08 | 6,840 | 75,954 |
| doubleq | 2.07 | 6,696 | 66,859 |
| paired | 1.93 | 6,228 | 60,748 |

![Development scores and left punch use by training bout](progress.png)

Each dot shows a tested checkpoint on the same 144 development bouts. Lines connect observations. The tables below retain each method’s best eligible checkpoint.

## Additional starts

We froze the development leader at Double DQN update 63 and compared it with two simple policies on 64 new starts. Each played both sides against all six opponents. These matches stay outside checkpoint selection and the final test.

| Selector | Wins | Draws | Losses | Score | Change from fixed left punch | Paired 95% interval |
|:---|---:|---:|---:|---:|---:|:---|
| doubleq/step_000063 | 509 | 230 | 29 | 81.25% | +2.86 pp | +1.24 to +4.56 pp |
| left_punch | 487 | 230 | 51 | 78.39% |  |  |
| response | 494 | 236 | 38 | 79.69% | +1.30 pp | -0.33 to +2.99 pp |

## Opening search

The search has completed 4 rounds. The training pool now includes 1 of the tested openings.
The last round tested the following finalists against doubleq/step_000063 on 32 fresh bouts each.

| Opening | Wins | Draws | Losses | Score |
|:---|---:|---:|---:|---:|
| hold then right_punch | 2 | 28 | 2 | 50.0% |
| left_punch then left_punch then left_punch then right_kick | 2 | 17 | 13 | 32.8% |
| left_punch then right_punch then left_punch then right_punch | 0 | 21 | 11 | 32.8% |
| left_punch then right_punch then right_punch | 0 | 21 | 11 | 32.8% |

## Training adjustments

| Method | Last evaluated selector | Most common action share | Current setting |
|:---|:---|---:|:---|
| ppo | ppo/step_000149 | 100.0% | explore |
| doubleq | doubleq/step_000150 | 44.6% | standard |
| paired | paired/step_000148 | 45.5% | standard |

## Response to kicks

A separate rule switches from a left to a right punch when the opponent shows a kick beyond about 0.50 m.
We checked the fixed rule on 16 new starts from both sides against all six opponents.
The score difference from repeating the left punch was +1.56 percentage points. The paired 95% interval was -0.78 to +4.17 points.
This experiment stays separate from the three learners and their final test.

| Selector | Opponents | Wins | Draws | Losses | Score |
|:---|:---|---:|---:|---:|---:|
| left_punch | All | 112 | 70 | 10 | 76.6% |
| left_punch | Right kick | 18 | 11 | 3 | 73.4% |
| response | All | 114 | 72 | 6 | 78.1% |
| response | Right kick | 22 | 9 | 1 | 82.8% |

## First checkpoint check in MuJoCo

| Selector | Bouts | Wins | Draws | Losses | Score | Falls | Points for | Points against |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| reference | 48 | 7 | 27 | 14 | 42.7% | 0.0% | 1.15 | 1.71 |
| ppo | 48 | 7 | 27 | 14 | 42.7% | 0.0% | 1.15 | 1.71 |
| doubleq | 48 | 12 | 19 | 17 | 44.8% | 0.0% | 1.31 | 1.65 |

## MuJoCo baselines

| Selector | Bouts | Wins | Draws | Losses | Score | Falls | Points for | Points against |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| left_punch | 144 | 96 | 43 | 5 | 81.6% | 0.0% | 2.31 | 0.56 |
| reference | 144 | 17 | 74 | 53 | 37.5% | 0.0% | 1.13 | 1.73 |
| right_kick | 144 | 9 | 77 | 58 | 33.0% | 0.0% | 1.49 | 2.10 |
| right_punch | 144 | 46 | 46 | 52 | 47.9% | 0.0% | 1.24 | 1.49 |

## MuJoCo development

| Selector | Bouts | Wins | Draws | Losses | Score | Falls | Points for | Points against |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| reference | 144 | 17 | 74 | 53 | 37.5% | 0.0% | 1.13 | 1.73 |
| left_punch | 144 | 96 | 43 | 5 | 81.6% | 0.0% | 2.31 | 0.56 |
| doubleq/step_000063 | 144 | 98 | 41 | 5 | 82.3% | 0.0% | 2.53 | 0.75 |
| paired/step_000001 | 144 | 96 | 43 | 5 | 81.6% | 0.0% | 2.31 | 0.56 |
| ppo/step_000115 | 144 | 96 | 43 | 5 | 81.6% | 0.0% | 2.31 | 0.56 |

| Selector | Hold | Guard | Left punch | Right punch | Right kick |
|:---|---:|---:|---:|---:|---:|
| reference | 0 | 0 | 0 | 1008 | 144 |
| left_punch | 0 | 0 | 1148 | 0 | 0 |
| doubleq/step_000063 | 31 | 73 | 839 | 227 | 12 |
| paired/step_000001 | 0 | 0 | 1148 | 0 | 0 |
| ppo/step_000115 | 33 | 0 | 1148 | 0 | 0 |

## mjlab cross check

| Selector | Bouts | Wins | Draws | Losses | Score | Falls | Points for | Points against |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| doubleq/step_000011 | 8 | 4 | 4 | 0 | 75.0% | 0.0% | 1.62 | 1.00 |
| left_punch | 8 | 6 | 2 | 0 | 87.5% | 0.0% | 1.62 | 0.25 |
| paired/step_000001 | 8 | 4 | 3 | 1 | 68.8% | 0.0% | 1.38 | 0.50 |
| ppo/step_000010 | 8 | 4 | 1 | 3 | 56.2% | 0.0% | 0.62 | 0.50 |
| reference | 8 | 0 | 6 | 2 | 37.5% | 0.0% | 0.62 | 0.88 |

## Development matches between learners

Results are from the first selector’s perspective.

| First selector | Opponent | Wins | Draws | Losses | Score |
|:---|:---|---:|---:|---:|---:|
| ppo/step_000115 | doubleq/step_000063 | 0 | 16 | 0 | 50.0% |
| ppo/step_000115 | paired/step_000001 | 0 | 16 | 0 | 50.0% |
| doubleq/step_000063 | paired/step_000001 | 0 | 16 | 0 | 50.0% |

Development scores are used for checkpoint selection. The final test is pending.

## Contact check

Across 180 short bouts, points by side were left_punch [43, 40], right_punch [9, 9].

The NPZ files appear after the first development panel. They are experimental simulation selectors. See [results.json](results.json) for the complete comparisons.
