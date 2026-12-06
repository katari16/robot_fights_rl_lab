"""Render GPU-measured contact states beside the actual collision geometry."""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fighter.model import build_spec


def render(directory, output):
    with np.load(directory / "left_punch-on.npz", allow_pickle=False) as first:
        robot_model = str(first["robot_model"])
    model = build_spec(robot_model).compile()
    model.vis.global_.offwidth, model.vis.global_.offheight = 1280, 720
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0, 0, 0.7]
    camera.distance, camera.azimuth, camera.elevation = 2.8, 98, -42
    visual = mujoco.MjvOption()
    visual.geomgroup[3:] = 0
    collision = mujoco.MjvOption()
    collision.geomgroup[:] = [1, 0, 0, 1, 1, 0]
    font = ImageFont.load_default(size=21)
    small = ImageFont.load_default(size=18)
    previews, sheets = [], []
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        mujoco.Renderer(model, 600, 640) as renderer,
        imageio.get_writer(
            str(output),
            fps=30,
            codec="libx264",
            quality=8,
            macro_block_size=2,
            ffmpeg_params=["-movflags", "+faststart"],
        ) as writer,
    ):
        for skill in ("left_punch", "right_punch", "right_kick"):
            raw = np.load(directory / f"{skill}-on.npz", allow_pickle=False)
            if str(raw["backend"]) != "mjlab":
                raise ValueError("This report requires measured mjlab trajectories")
            poses, forces = raw["qpos"], raw["force"]
            peak = int(np.argmax(forces))
            rgba = model.geom_rgba.copy()
            for frame in range(180):
                i = min(round(frame * 50 / 30), len(poses) - 1)
                data.qpos[:] = poses[i]
                mujoco.mj_forward(
                    model, data
                )  # Rendering only; no reconstructed force is reported.
                img = Image.new("RGB", (1280, 720), "#0d141d")
                draw = ImageDraw.Draw(img)
                draw.text(
                    (24, 15),
                    f"G1 contact test / mjlab GPU / {skill.replace('_', ' ')}",
                    font=font,
                    fill="#e5edf4",
                )
                for panel, option in enumerate((visual, collision)):
                    model.geom_rgba[:] = rgba
                    if panel:
                        for g in range(model.ngeom):
                            if "collision" in model.geom(g).name:
                                model.geom_rgba[g] = (
                                    [0.13, 0.8, 0.65, 1]
                                    if model.geom(g).name.startswith("g1_0/")
                                    else [0.5, 0.4, 1, 1]
                                )
                    renderer.update_scene(data, camera, scene_option=option)
                    if forces[i] > 0.1:
                        sc = renderer.scene
                        mujoco.mjv_initGeom(
                            sc.geoms[sc.ngeom],
                            mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.025, 0.025, 0.025]),
                            raw["contact_position"][i],
                            np.eye(3).ravel(),
                            np.array([1.0, 0.8, 0.05, 1.0]),
                        )
                        sc.ngeom += 1
                    img.paste(Image.fromarray(renderer.render()), (panel * 640, 55))
                    draw.text(
                        (24 + panel * 640, 62),
                        "Robot surfaces" if panel == 0 else "Collision geometry",
                        font=small,
                        fill="#e5edf4",
                    )
                model.geom_rgba[:] = rgba
                force = float(forces[i])
                seen = float(max(forces[: i + 1]))
                draw.text(
                    (24, 661),
                    f"Contact force {force:.1f} N   /   peak {seen:.1f} N   /   {frame / 30:.2f} s",
                    font=font,
                    fill="#21d7b8",
                )
                draw.text(
                    (24, 693),
                    "Yellow marker = measured contact location. Recorded physical states; GigaBrain supplies joint targets.",
                    font=small,
                    fill="#aebdcb",
                )
                writer.append_data(np.asarray(img))
                if abs(i - peak) < 1:
                    img.save(output.parent / f"{output.stem}-{skill}.jpg")
                    sheets.append(img.resize((640, 360)))
                    if skill == "right_kick":
                        img.save(output.with_suffix(".poster.jpg"))
                if skill == "right_kick" and 30 <= frame < 135 and frame % 3 == 0:
                    previews.append(img.resize((768, 432)).quantize(colors=96))
    if sheets:
        sheet = Image.new("RGB", (640 * len(sheets), 360))
        for i, img in enumerate(sheets):
            sheet.paste(img, (640 * i, 0))
        sheet.save(output.with_suffix(".jpg"))
    if previews:
        previews[0].save(
            output.with_suffix(".gif"),
            save_all=True,
            append_images=previews[1:],
            duration=100,
            loop=0,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.directory, args.output)
