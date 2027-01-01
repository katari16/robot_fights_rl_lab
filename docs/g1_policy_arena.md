# G1 policy arena

[Watch Revised 32 fight Impact 32](experiments/fighter/native5/challenge/ranked.mp4) · [Watch the mixed starter kick](experiments/fighter/native5/challenge/practice.mp4) · [Watch the refined kick](experiments/fighter/native5/challenge/refined.mp4) · [Download the trained challenger](../fighter/checkpoints/challenge/revised32.onnx)

The question is whether your planner can beat a fixed opponent when both robots have the same skills. Upload an ONNX file, enter a username and select **Run match**. You can also pick **Revised 32** to try a trained planner or **Jab** and **Mixed** to try simple examples.

[![A G1 match with the replay timeline and scores](experiments/fighter/native5/challenge/arena.jpg)](experiments/fighter/native5/challenge/ranked.mp4)

## Match format

Impact 32 is the frozen [impulse reward experiment](native5.md#training-credit-for-impulse) at update 32. We use its highest scoring legal action. Both G1s start in guard. We run four starting gaps of 0.41, 0.56, 0.67 and 0.83 m, each twice with seats swapped. Each pair shares the same heading and motor delay seed. A bout lasts up to 12 seconds after a one second settling period.

A valid strike scores once when forward impulse reaches 1 N·s over the full 100 ms contact window. Incomplete windows at the bell do not count. Leaving the ring or staying down for 1.5 seconds loses the bout, even with a points lead. Simultaneous losses are a draw. Otherwise the most points wins. The match score is `(wins + 0.5 × draws) / 8`.

The standings show the latest completed ranked match for each username and checkpoint digest. **Practice** applies the [experimental](g1_strike_speed.md) or [refined](g1_strike_speed.md#further-trials) motions to both robots. These results only appear in history. A motion flag means at least one G1 exceeded a joint range by 0.02 rad or exceeded the reference speed limit. Flags are diagnostic. The score still follows the bout rules.

## Initial results

| Ranked challenger | Wins | Draws | Losses | Points for and against | Score | Flagged bouts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Revised 32 | 2 | 2 | 4 | 16 to 19 | 37.5% | 0 |
| Jab | 1 | 0 | 7 | 6 to 33 | 12.5% | 0 |
| Mixed | 1 | 0 | 7 | 9 to 33 | 12.5% | 2 |

The first video shows ranked bout eight, a 4 to 4 draw. The second shows a selected 4 to 2 practice win. The third shows a 3 to 1 win with three refined kick attempts. The [complete records](experiments/fighter/native5/challenge/results.json) include losing rounds and motion flags. These public starts are useful for development. Eight bouts against one opponent give a coarse score. GPU contact variation can change later decisions even at fixed seeds. Across three identical practice submissions, Mixed scored 12.5%, 18.75% and 31.25%.

## Policy interface

The [contract](../fighter/checkpoints/challenge/contract.json) specifies all 223 observation indices, joint order and 33 commands. [starter.py](../fighter/planner/starter.py) generates two editable examples using NumPy and ONNX. The [joint controller evaluator](controller_eval.md) remains available for balance and disturbance tests.

| Float32 tensor | Shape | Meaning |
| --- | --- | --- |
| `obs` | `[1, 223]` | Both robots, active skills, ring geometry, score and time |
| `mask` | `[1, 33]` | Legal commands have value one |
| `logits` | `[1, 33]` | Higher values indicate preferred commands |

The host masks illegal commands and takes the highest logit, breaking ties by lowest index. Command zero continues the current skill. The planner still receives observations while a skill is busy. Optional `state_NAME` inputs pair with `next_NAME` outputs of the same fixed shape. Each bout has independent memory, initially zero. Use one self contained deterministic ONNX graph up to 64 MiB with finite outputs and absolute logits at most one million.

Both planners observe the same instant, in their own heading frames. They submit choices before either robot moves. The scheduler resolves combinations, then GigaBrain tracks the references. The mode 15 boxing G1s use delayed AGILE motors and full physical contacts. Only the server steps the physics. The mjswan viewer displays recorded poses.

```mermaid
flowchart LR
    A[ONNX upload] --> B[Restricted CPU worker]
    B --> D[Legal skill choices at 50 Hz]
    C[Frozen PufferLib 5 opponent] --> D
    D --> E[GigaBrain on both G1s]
    E --> F[MuJoCo Warp at 500 Hz]
    F -->|State and mask| B
    F -->|State and mask| C
    F --> G[Referee]
    G --> H[Standings and replay]
```

The submission and replay workflow draws on [Kaggle simulation competitions](https://github.com/Kaggle/kaggle-cli/blob/main/docs/simulation_competitions.md) and [AI Arena](https://aiarena.github.io/general/architecture.html). Simultaneous decisions follow the [PettingZoo Parallel API](https://pettingzoo.farama.org/api/parallel/) model. The fixed opponent makes each result directly interpretable without a population rating.

## Run locally

Use Linux with a CUDA GPU and libseccomp. Follow the [native setup](native5.md#reproduce) through the PufferLib build and fetch the [punch actor](native5.md#reproduce-the-punch-comparisons). Practice additionally needs the [fitted strike references](g1_strike_tracking.md#reproduce). No new training is required. Run from the repository root.

```bash
uv sync --project simulation --locked
py=fighter/.venv/bin/python
s=fighter/output/planner
ref=5526fd2aecfd08c97da889dcd326ffd4e9603cb2
git fetch origin native5-results
git show "$ref:combat33_impact/step_000032.npz" > "$s/impact32_export.npz"
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -m fighter.challenge_server --checkpoint "$s/impact32_export.npz" --no-browser
```

Open [the local viewer](http://127.0.0.1:18774). For a remote machine, first run `ssh -N -L 18774:127.0.0.1:18774 hans-dev` on your laptop. The service listens only on loopback. Usernames are unverified labels. Anyone with access can inspect match history. Keep it private. Submitted models are stored outside the static directory and loaded only by the restricted worker. Public hosting would require authentication, storage quotas and stronger isolation.

Select a bout and copy the URL to return to that replay. The timeline marks scoring events. The bout buttons show challenger points first, while the live overlay follows physical seats. **Replay JSON** downloads poses, actions, clip starts, scores and metadata. In the file all pairs follow seat order, and `seat` identifies the challenger. Frame zero is the settled pose. Each later frame contains the decision and resulting state. Completed matches persist under `fighter/output/challenge/private`. A server restart discards queued and running jobs.

## Development

To convert a trusted Combat 33 checkpoint, the [exporter](../fighter/planner/export_planner.py) reconstructs the two recurrent layers and omits the critic. The verification step compares both states and every logit with native CUDA over 64 steps. Revised 32 had a maximum logit difference below 0.000001.

```bash
git show "$ref:combat33_revised/step_000032.npz" > "$s/revised32_export.npz"
"$py" -m fighter.planner.export_planner "$s/revised32_export.npz" "$s/revised32.onnx" --verify
"$py" -m fighter.planner.challenge_video result.json bout.mp4 --bout 1
```

The local API accepts raw ONNX bytes at `POST /api/upload` with `X-Username`, `X-Filename` and `X-RSL-Eval: 1`. Send the returned model ID as `{"model":"…","mode":"ranked"}` to `POST /api/run` with the same evaluation header. Practice modes are `practice` and `refined`. Poll `GET /api/status/{id}` until completion, then fetch `GET /api/result/{id}`. The [Chromium test](../fighter/tests/check_challenge_browser.py) submits a real practice match and verifies refresh, downloads, history and both screen sizes.
