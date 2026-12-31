# G1 simulation results

The three main learners use frozen GigaBrain controllers in contact physics. Each targets 52 active hours. Scores count one point per win and half a point per draw.

[Training and evaluation protocol](https://github.com/katari16/robot_fights_rl_lab/blob/feat/g1-skill-fighter/docs/state_league.md)

| Method | Active hours | Training bouts | Skill choices |
|:---|---:|---:|---:|
| ppo | 24.00 | 69,012 | 1,424,544 |
| doubleq | 24.01 | 67,140 | 717,768 |
| paired | 23.79 | 66,708 | 892,948 |

![Development scores and left punch use by training bout](progress.png)

Each dot shows a tested checkpoint on the same 144 development bouts. Lines connect observations. The tables below retain each method’s best eligible checkpoint.

## Whole body control under contact

A separate controller has trained on 31,968 MuJoCo trials. It adjusts GigaBrain joint targets 50 times per second. The league above still uses the original controller.

### Development comparison at update 960

Each controller runs separately in both lanes on the same starts. A pass requires the expected contact, movement completion, balance, recovery and joint checks.

| Test | GigaBrain passes | With correction | Contacts per controller, base / corrected |
|:---|---:|---:|---:|
| Incoming pad | 60 / 80 | 60 / 80 | 80 / 80 |
| Spring pad | 48 / 48 | 48 / 48 | 48 / 48 |
| Unloaded | 18 / 20 | 20 / 20 | 0 / 0 |

Across both pad tests, the pass rate changed by +0.0 percentage points. The paired 95% interval was -6.2 to +6.2 points. [Cases and weights](balance_dev.json).

Mean peak tilt changed from 9.39° to 8.31°. The G1 settled in 128 of 128 loaded trials with GigaBrain and 128 with the correction.

[Update 360](balance_best.json) passed the development checks.

### Fresh starts comparison at update 23

Each controller runs separately in both lanes on the same starts. A pass requires the expected contact, movement completion, balance, recovery and joint checks.

| Test | GigaBrain passes | With correction | Contacts per controller, base / corrected |
|:---|---:|---:|---:|
| Incoming pad | 78 / 120 | 79 / 120 | 120 / 120 |
| Spring pad | 72 / 72 | 72 / 72 | 72 / 72 |
| Unloaded | 30 / 30 | 30 / 30 | 0 / 0 |

Across both pad tests, the pass rate changed by +0.5 percentage points. The paired 95% interval was -3.1 to +4.2 points. [Cases and weights](balance_replication.json).

Mean peak tilt changed from 10.38° to 8.88°. The G1 settled in 191 of 192 loaded trials with GigaBrain and 190 with the correction.

### Effect of contact during training

We repeated 23 updates with the pads parked. On the same fresh starts, the controller trained with contact passed 151 of 192 loaded trials. The one trained without contact passed 150. The paired 95% interval for the difference was -2.6 to +3.6 percentage points.

[Unloaded training results](balance_ablation.json) · [Original development checkpoint](balance_replication_source.json)

### Contact with another G1

On 90 short exchanges per controller, GigaBrain made contact, completed the movement, stayed upright and settled 84 times. Update 23 did so 84 times. The paired 95% interval for the difference was +0.0 to +0.0 percentage points.

Both sides followed fixed skill requests. This test has no match scoring. [Individual exchanges](balance_transfer.json).

## Step timing in MuJoCo

The original selector is [paired update 413](paired413.npz). The challenger can take one forward step after the opening exchange. The comparison uses a fixed timing rule. Only the challenger has the extra move.

| Opponents | Selector | Wins | Draws | Losses | Score | Steps |
|:---|:---|---:|---:|---:|---:|---:|
| Paired 413 | Original | 1 | 126 | 1 | 50.00% | 0 |
| Paired 413 | Delayed step | 41 | 76 | 11 | 61.72% | 96 |
| Paired 413 on new starts | Original | 2 | 124 | 2 | 50.00% | 0 |
| Paired 413 on new starts | Delayed step | 51 | 68 | 9 | 66.41% | 94 |
| Six opponents | Original | 115 | 71 | 6 | 78.39% | 0 |
| Six opponents | Delayed step | 123 | 61 | 8 | 79.95% | 53 |

Each start was played from both sides. The [first comparison](step_confirm.json), [repeat on 64 new starts](step_replication.json) and [six opponent panel](step_panel.json) are separate from the main league.

### Learned timing

The separate timing policy has trained on 72,600 bouts and 36,300 matched choices. Both robots can step during self play.

At update 3000, the candidate scored 72.92% across 120 development bouts. The original selector scored 60.42%. The paired 95% interval for the difference was +3.33 to +22.92 percentage points.

The retained timing policy is [update 2300](timing.npz). It requires the timing runner and paired413.npz.

### Timing update 2300

The [self play viewer](https://github.com/katari16/robot_fights_rl_lab/blob/feat/g1-skill-fighter/docs/state_league.md#watch-self-play) uses [timing 2300](timing2300.npz) with [paired 413](paired413.npz). The [mirror matches](timing2300_vs_timing2300.json) use the same policy for both sides.

| Opponents | Policy | Wins | Draws | Losses | Ring exits | Score |
|:---|:---|---:|---:|---:|---:|---:|
| Six standard | doubleq63 | 509 | 230 | 29 | 0 | 81.25% |
| Six standard | timing2300 | 572 | 144 | 52 | 2 | 83.85% |
| Three with footwork | rule | 39 | 210 | 135 | 0 | 37.50% |
| Three with footwork | timing2300 | 78 | 278 | 28 | 0 | 56.51% |

Relative to Double DQN 63, timing 2300 scored +2.60 percentage points. The paired 95% interval was +0.07 to +5.21 points.

Relative to the fixed rule, timing 2300 scored +19.01 percentage points. The paired 95% interval was +12.37 to +25.65 points.

Each comparison uses 64 starts and both sides. Only timing 2300 has a step in the standard comparison. Both sides can step in the second comparison, which includes the two contestants as opponents and [timing 1300](timing1300.npz).

### Second approach

The follow up policy has trained on 11,688 bouts and 2,852 matched choices. Its opening policy stays frozen at update 2300.

At update 400, the challenger scored 70.00% and the frozen opening scored 65.83% in development.
Retained [update 100](followup.npz).

## Additional starts

Each selector played both sides against all six opponents on 64 additional starts. These matches stay outside checkpoint selection and the final test.

| Selector | Wins | Draws | Losses | Score | Change from fixed left punch | Paired 95% interval |
|:---|---:|---:|---:|---:|---:|:---|
| doubleq/step_000063 | 509 | 230 | 29 | 81.25% | +2.86 pp | +1.24 to +4.56 pp |
| left_punch | 487 | 230 | 51 | 78.39% |  |  |
| paired/step_000696 | 476 | 249 | 43 | 78.19% | -0.20 pp | -2.15 to +1.82 pp |
| response | 494 | 236 | 38 | 79.69% | +1.30 pp | -0.33 to +2.99 pp |

[Paired update 696](paired696.npz) scored -3.06 percentage points relative to [Double DQN update 63](doubleq63.npz). The paired 95% interval was -4.82 to -1.30 points.

## Opening search

The search has completed 42 rounds. The training pool now includes 8 of the tested openings.
The last round tested the following finalists against ppo/step_001492 on 32 fresh bouts each.

| Opening | Wins | Draws | Losses | Score |
|:---|---:|---:|---:|---:|
| left_punch then left_punch then hold then hold then hold | 0 | 31 | 1 | 48.4% |
| left_punch then left_punch then left_punch then hold then hold | 0 | 31 | 1 | 48.4% |
| left_punch then left_punch then hold then left_punch then hold | 0 | 31 | 1 | 48.4% |
| left_punch then right_punch then hold then left_punch then hold | 0 | 30 | 2 | 46.9% |

## Training adjustments

| Method | Last evaluated selector | Most common action share | Current setting |
|:---|:---|---:|:---|
| ppo | ppo/step_001904 | 42.5% | standard |
| doubleq | doubleq/step_001850 | 35.7% | standard |
| paired | paired/step_001834 | 37.0% | standard |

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
| doubleq/step_001597 | 144 | 104 | 38 | 2 | 85.4% | 0.0% | 2.56 | 0.69 |
| paired/step_000696 | 144 | 102 | 41 | 1 | 85.1% | 0.0% | 2.44 | 0.68 |
| ppo/step_001492 | 144 | 106 | 34 | 4 | 85.4% | 0.0% | 2.74 | 0.72 |

| Selector | Hold | Guard | Left punch | Right punch | Right kick |
|:---|---:|---:|---:|---:|---:|
| reference | 0 | 0 | 0 | 1008 | 144 |
| left_punch | 0 | 0 | 1148 | 0 | 0 |
| doubleq/step_001597 | 81 | 161 | 668 | 240 | 68 |
| paired/step_000696 | 1317 | 382 | 559 | 101 | 37 |
| ppo/step_001492 | 478 | 0 | 852 | 291 | 0 |

## mjlab cross check

| Selector | Bouts | Wins | Draws | Losses | Score | Falls | Points for | Points against |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| doubleq/step_001597 | 8 | 5 | 3 | 0 | 81.2% | 0.0% | 1.88 | 0.62 |
| left_punch | 8 | 6 | 2 | 0 | 87.5% | 0.0% | 1.62 | 0.25 |
| paired/step_000696 | 8 | 7 | 1 | 0 | 93.8% | 0.0% | 3.12 | 0.38 |
| ppo/step_001492 | 8 | 6 | 2 | 0 | 87.5% | 0.0% | 2.00 | 0.62 |
| reference | 8 | 0 | 6 | 2 | 37.5% | 0.0% | 0.62 | 0.88 |

## Development matches between learners

Results are from the first selector’s perspective.

| First selector | Opponent | Wins | Draws | Losses | Score |
|:---|:---|---:|---:|---:|---:|
| ppo/step_001492 | doubleq/step_001597 | 1 | 15 | 0 | 53.1% |
| ppo/step_001492 | paired/step_000696 | 2 | 14 | 0 | 56.2% |
| doubleq/step_001597 | paired/step_000696 | 0 | 16 | 0 | 50.0% |

Development scores are used for checkpoint selection. The final test is pending.

## Contact check

Across 180 short bouts, points by side were left_punch [43, 40], right_punch [9, 9].

The NPZ files appear after the first development panel. They are experimental simulation selectors. See [results.json](results.json) for the complete comparisons.
