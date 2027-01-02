"""Replay a scored development bout with both selectors on identical starts."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

from fighter.league.arena import STORE, bout, exported, make_arena
from fighter.league.benchmark import OPPONENTS, selector
from fighter.league.rollouts import anchors


def record(env, name, rival, seed, checkpoint=None):
    path = STORE / "dev" / (name.replace("/", "_") + ".json")
    fixture = json.loads(Path(__file__).with_name("replay_fixture.json").read_text())
    if seed == 52008 and rival == "right_kick" and name in fixture:
        expected = fixture[name]
    else:
        expected = next(
            r
            for r in json.loads(path.read_text())["matches"]
            if r["rival"] == rival and r["seed"] == seed and r["side"] == 0
        )
    weights = exported(checkpoint) if checkpoint else selector(name)
    env.recording = []
    _, result = bout(env, weights, rival, anchors()[rival], seed, 0)
    if result != expected or len(env.recording) != result["ticks"]:
        raise ValueError(f"{name} did not reproduce the measured bout")
    print(name, result, flush=True)
    return env.recording


def render(
    model,
    traces,
    names,
    rival,
    seed,
    output,
    *,
    poster_frame=45,
    panel="Development",
    footer=None,
):
    single = len(traces) == 1
    w, h = (1152, 648) if single else (768, 552)
    width = w * len(traces)
    fps = 30
    model.vis.global_.offwidth, model.vis.global_.offheight = w, h
    data = mujoco.MjData(model)
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    # Rendering happens only after both recorded matches have been verified.
    # Hide the near wall and rail so the support feet remain visible.
    for i in range(model.ngeom):
        geom = model.geom(i)
        if geom.bodyid[0] == 0 and geom.pos[1] < -1.5:
            geom.rgba[3] = 0
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = (
        (2.35 if single else 2.55),
        101,
        -23,
    )
    camera.lookat[:] = [0, 0, 0.66]
    fonts = get_data_path() + "/fonts/ttf/DejaVuSans"
    title = ImageFont.truetype(fonts + "-Bold.ttf", 25)
    label = ImageFont.truetype(fonts + ".ttf", 20)
    small = ImageFont.truetype(fonts + ".ttf", 17)
    frames = round(max(map(len, traces)) * fps / 50)
    output.parent.mkdir(exist_ok=True, parents=True)
    partial = output.with_suffix(".partial.mp4")
    with (
        mujoco.Renderer(model, h, w) as renderer,
        imageio.get_writer(
            str(partial),
            fps=fps,
            codec="libx264",
            quality=7,
            macro_block_size=2,
            ffmpeg_params=["-movflags", "+faststart"],
        ) as writer,
    ):
        for frame in range(frames):
            tick = min(round(frame * 50 / fps), max(map(len, traces)) - 1)
            img = Image.new("RGB", (width, h + 148), "#0d1420")
            draw = ImageDraw.Draw(img)
            for i, trace in enumerate(traces):
                pose, score, skills, *details = trace[min(tick, len(trace) - 1)]
                x = i * w
                data.qpos[:] = pose
                mujoco.mj_forward(model, data)
                camera.lookat[:2] = (pose[:2] + pose[36:38]) * 0.5
                renderer.update_scene(data, camera, scene_option=option)
                img.paste(Image.fromarray(renderer.render()), (x, 76))
                draw.text((x + 24, 14), names[i], font=title, fill="#f3f6fa")
                draw.text(
                    (x + 24, 48),
                    details[0]
                    if details
                    else "Both robots   /   Unitree G1   /   MuJoCo"
                    if single
                    else "Red gloves   /   Unitree G1   /   MuJoCo",
                    font=small,
                    fill="#9aacc2",
                )
                draw.text(
                    (x + w - 30, 35),
                    f"{score[0]}    :    {score[1]}",
                    anchor="rm",
                    font=title,
                    fill="#f3f6fa",
                )
                for j, (px, color) in enumerate(
                    ((x + 24, "#72e7cf"), (x + w - 24, "#c6a9ff"))
                ):
                    draw.text(
                        (px, h + 96),
                        (("Red   /   " if j == 0 else "Blue   /   ") if single else "")
                        + skills[j].replace("_", " ").title(),
                        anchor="lm" if j == 0 else "rm",
                        font=label,
                        fill=color,
                    )
            if not single:
                draw.line((w, 0, w, h + 148), fill="#243347", width=3)
            draw.text(
                (24, h + 129),
                (footer or f"{panel} start {seed}")
                if single
                else f"{panel} start {seed}   /   {rival.replace('_', ' ')} opponent",
                anchor="lm",
                font=small,
                fill="#9aacc2",
            )
            draw.text(
                (width - 24, h + 129),
                f"{(tick + 1) / 50:04.1f} s",
                anchor="rm",
                font=small,
                fill="#9aacc2",
            )
            draw.line(
                (0, h + 146, (frame + 1) * width / frames, h + 146),
                fill="#72e7cf",
                width=3,
            )
            writer.append_data(np.asarray(img))
            if frame == poster_frame:
                img.save(output.with_suffix(".jpg"))
    partial.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=52008)
    parser.add_argument("--rival", choices=OPPONENTS, default="right_kick")
    parser.add_argument("--player", default="doubleq/step_000063")
    parser.add_argument(
        "--checkpoint", type=Path, help="Local copy of the published selector"
    )
    args = parser.parse_args()
    if (
        args.player.split("/step_")[0] not in ("ppo", "doubleq", "paired")
        or not args.player.partition("/step_")[2].isdigit()
    ):
        parser.error("Use a league player name such as doubleq/step_000063")
    env = make_arena()
    traces = [
        record(env, "reference", args.rival, args.seed),
        record(env, args.player, args.rival, args.seed, args.checkpoint),
    ]
    output = (
        STORE / f"replay_{args.player.replace('/', '_')}_{args.rival}_{args.seed}.mp4"
    )
    method, step = args.player.split("/step_")
    label = {"doubleq": "Double DQN", "ppo": "PPO", "paired": "Paired"}[method]
    render(
        env.world.model,
        traces,
        ["Original selector", f"{label}    /    Update {int(step)}"],
        args.rival,
        args.seed,
        output,
    )
    print(output, flush=True)


if __name__ == "__main__":
    main()
