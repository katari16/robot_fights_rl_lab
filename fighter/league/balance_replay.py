"""Verify and render independent GigaBrain rollouts from a contact evaluation."""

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

from fighter.league.balance import VERSION
from fighter.league.balance_env import LANES, TICKS, ZERO, BalanceWorld, Case


def replay(world, report, seed):
    if report["version"] != VERSION:
        raise ValueError("Incompatible evaluation")
    row = next(
        r for r in report["matches"] if r["case"]["seed"] == seed and r["lane"] == 0
    )
    case = Case(**row["case"])
    traces = []
    for key, weights in (("base", ZERO), ("actor", np.asarray(report["weights"]))):
        trace = []
        result = world.trial(case, (weights, weights), record=trace)[0]
        if result != row[key] or len(trace) != TICKS:
            raise ValueError(
                f"{key} did not reproduce the saved measurement for {seed}"
            )
        traces.append(np.asarray(trace))
    return case, row, traces


def render(report, seeds, output, *, replay_fn=replay, candidate_label=None):
    w, h, fps = 640, 516, 25
    world = BalanceWorld()
    model = world.model
    model.vis.global_.offwidth, model.vis.global_.offheight = w, h
    data = mujoco.MjData(model)
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    # Draw only lane zero. Both controllers run independently in the same lane.
    for i in range(model.ngeom):
        g = model.geom(i)
        if (g.bodyid[0] == 0 and (g.pos[1] < -1.5 or g.pos[0] < -1.5)) or model.body(
            g.bodyid[0]
        ).name.startswith(("g1_1/", "load1")):
            g.rgba[3] = 0
    model.geom("pad0").rgba[:] = [0.26, 0.54, 0.73, 0.72]
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 2.25, 4, -14
    fonts = get_data_path() + "/fonts/ttf/DejaVuSans"
    title = ImageFont.truetype(fonts + "-Bold.ttf", 24)
    label = ImageFont.truetype(fonts + ".ttf", 20)
    small = ImageFont.truetype(fonts + ".ttf", 17)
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
        for index, seed in enumerate(seeds):
            case, row, traces = replay_fn(world, report, seed)
            print("Verified", seed, case.mode, case.skill, flush=True)
            kind = {
                "moving": f"Incoming pad from {case.direction}",
                "resistance": "Spring pad",
                "clean": "Unloaded",
            }[case.mode]
            description = f"{kind}    /    {case.skill.replace('_', ' ').title()}    /    Start {seed}"
            peak = np.zeros(2)
            for tick in range(TICKS):
                show = tick % 2 == 1
                if show:
                    img = Image.new("RGB", (w * 2, h + 164), "#0d1420")
                    draw = ImageDraw.Draw(img)
                    draw.text(
                        (24, 23), description, font=label, fill="#ecf1f8", anchor="lm"
                    )
                    draw.text(
                        (2 * w - 24, 23),
                        f"MuJoCo     /     {(tick + 1) / 50:0.2f} s",
                        font=small,
                        fill="#a9bbd0",
                        anchor="rm",
                    )
                for i, (name, key, color) in enumerate(
                    (
                        ("GigaBrain", "base", "#92d9f4"),
                        (
                            candidate_label
                            or f"GigaBrain + correction   /   {report['step']}",
                            "actor",
                            "#76edcc",
                        ),
                    )
                ):
                    pose = traces[i][tick]
                    peak[i] = max(
                        peak[i],
                        np.degrees(
                            np.arccos(
                                np.clip(1 - 2 * (pose[4] ** 2 + pose[5] ** 2), -1, 1)
                            )
                        ),
                    )
                    if not show:
                        continue
                    data.qpos[:] = pose
                    mujoco.mj_forward(model, data)
                    camera.lookat[:] = [pose[0], pose[1] - 0.08, 0.68]
                    renderer.update_scene(data, camera, scene_option=option)
                    x = i * w
                    img.paste(Image.fromarray(renderer.render()), (x, 88))
                    draw.text((x + 24, 63), name, font=title, fill=color, anchor="lm")
                    contact = row[key].get("limb_tick", row[key]["first_tick"])
                    if contact >= 0 and tick >= contact:
                        draw.text(
                            (x + w - 24, 64),
                            f"Touch at {contact / 50:.2f} s",
                            font=small,
                            fill="#d0dbe7",
                            anchor="rm",
                        )
                    drift = np.linalg.norm(pose[:2] - [LANES[0], 0])
                    draw.text(
                        (x + 24, h + 113),
                        f"Peak tilt   {peak[i]:.1f}°      Displacement   {drift:.2f} m",
                        font=label,
                        fill="#f3f6fa",
                        anchor="lm",
                    )
                    if tick >= TICKS - 50:
                        draw.text(
                            (x + w - 24, h + 113),
                            "Pass" if row[key]["passed"] else "Fail",
                            font=title,
                            fill=color if row[key]["passed"] else "#ffb597",
                            anchor="rm",
                        )
                if not show:
                    continue
                draw.line((w, 46, w, h + 129), fill="#243347", width=3)
                draw.text(
                    (24, h + 145),
                    "G1 contact evaluation    /    Development examples    /    Camera follows the pelvis",
                    font=small,
                    fill="#a9bbd0",
                    anchor="lm",
                )
                draw.line(
                    (0, h + 162, (tick + 1) * 2 * w / TICKS, h + 162),
                    fill="#76edcc",
                    width=3,
                )
                if (
                    index == 0
                    and tick // 2
                    == max(0, row["base"]["first_tick"] + (0 if candidate_label else 5))
                    // 2
                ):
                    img.save(output.with_suffix(".jpg"), quality=92)
                writer.append_data(np.asarray(img))
    partial.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    render(json.loads(args.report.read_text()), args.seeds, args.output)
