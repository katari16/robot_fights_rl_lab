"""Normal-speed, fixed-camera comparisons of fitted references and physics trials."""

import argparse
import hashlib
import json
from pathlib import Path

import imageio.v2 as io
import mujoco as mj
import numpy as np
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

from fighter.model import build_spec
from fighter.specialists import STRIKES
from fighter.specialists.train import RATE, reference

W, H = 720, 720
NAVY = "#0e1b2c"
TEAL = "#71efda"
BOLD = ImageFont.truetype(get_data_path() + "/fonts/ttf/DejaVuSans-Bold.ttf", 25)
SMALL = ImageFont.truetype(get_data_path() + "/fonts/ttf/DejaVuSans.ttf", 20)
MONO = ImageFont.truetype(get_data_path() + "/fonts/ttf/DejaVuSansMono.ttf", 19)


def verified(folder, filename, manifest, key):
    info = json.loads((folder / manifest).read_text())
    path = folder / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != info[key]:
        raise ValueError(f"Trace digest mismatch in {folder}")
    return info, np.load(path, allow_pickle=False)


def encode(path, images):
    with io.get_writer(
        str(path),
        fps=RATE,
        codec="libx264",
        quality=8,
        macro_block_size=2,
        ffmpeg_params=[
            "-movflags",
            "+faststart",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-g",
            "50",
        ],
    ) as stream:
        count = 0
        for image in images:
            stream.append_data(np.asarray(image))
            count += 1
    with io.get_reader(str(path)) as movie:
        if (
            movie.count_frames() != count
            or abs(movie.get_meta_data()["fps"] - RATE) > 0.01
        ):
            raise ValueError("Incorrect playback duration")
    print(path, count)


def view(m, d, renderer, cam, q, shells=False):
    d.qpos[:] = q
    mj.mj_fwdPosition(m, d)
    opt = mj.MjvOption()
    opt.geomgroup[3] = int(shells)
    if shells:
        opt.geomgroup[2] = 0
    renderer.update_scene(d, camera=cam, scene_option=opt)
    return renderer.render()


def pair(left, right, label, a, b, t, detail):
    image = Image.new("RGB", (2 * W, H + 130), NAVY)
    image.paste(Image.fromarray(left), (0, 74))
    image.paste(Image.fromarray(right), (W, 74))
    draw = ImageDraw.Draw(image)
    draw.rectangle((W - 1, 74, W + 1, H + 74), fill=NAVY)
    draw.text((26, 20), label, font=BOLD, fill="white")
    draw.text(
        (2 * W - 26, 36),
        f"{t / RATE:4.2f} s   /   1×",
        font=MONO,
        fill=TEAL,
        anchor="rm",
    )
    for x, title in ((22, a), (W + 22, b)):
        draw.text(
            (x, 94), title, font=BOLD, fill="white", stroke_width=2, stroke_fill=NAVY
        )
    draw.text((24, H + 92), detail, font=SMALL, fill="#c9dce6")
    return image


def replay_knee(folder, m, d, renderer, cam):
    _, archive = verified(folder, "admission.npz", "admission.json", "trace_sha256")
    # This is the exact original right-knee example from the action gallery.
    tr = archive["trace"]
    ids = np.flatnonzero(
        (archive["action"] == 19) & (archive["side"] == 0) & (tr[-1, :, 72] > 0)
    )
    impulse = tr[-1, ids, 73]
    w = ids[np.argmin(abs(impulse - np.median(impulse)))]
    rows = tr[:118, w]
    cam.azimuth = 99
    cam.lookat[:] = [*((rows[0, :2] + rows[0, 36:38]) * 0.5), 0.66]
    for t, row in enumerate(rows):
        q = row[:72]
        left = view(m, d, renderer, cam, q)
        right = view(m, d, renderer, cam, q, True)
        pairs = set()
        for contact in d.contact:
            a, b = sorted(m.geom(int(g)).name for g in contact.geom)
            if a == "g1_0/right_shin_collision_cad" and b.startswith("g1_1/"):
                other = b[5:].removesuffix("_collision_cad")
                pairs.add(
                    {"left_hip_yaw_link": "left thigh", "left_shin": "left shin"}.get(
                        other, other.replace("_", " ")
                    )
                )
        touched = ", ".join(sorted(pairs)) or "clear"
        yield pair(
            left,
            right,
            "Right knee   /   Original replay",
            "Visual meshes",
            "Opponent collision surfaces",
            t,
            f"Right shin at this frame    {touched}      •      Scored impulse    {row[73]:.2f} N·s      •      Blue pelvis movement    {100 * (row[36] - rows[0, 36]):+.1f} cm",
        )


def compare(folder, m, d, renderer, cam, level, output, landed):
    info, archive = verified(folder, "trials.npz", "summary.json", "sha256")
    tr = archive["trace"]
    j = archive["labels"].tolist().index(level)
    if j < 2:
        raise ValueError("Select fitted or a residual level")
    for i, skill in enumerate(STRIKES):
        q, sha = reference(skill, 1, True)
        if sha != info["reference"][skill]:
            raise ValueError("Retargeting changed since the physics trial")
        # Show a matched, stationary-opponent trial close to median starting distance.
        ids = np.flatnonzero((archive["side"][i] == 0) & (archive["rival"][i] == 0))
        gap = archive["gap"][i]
        if landed:
            # Show matched clips from the first and new controllers. Use the
            # median successful attempt, including the original if it missed.
            rows = archive["rows"][i, j]
            ids = ids[
                (rows[ids, 0] > 0)
                & (rows[ids, 4] > 0)
                & (rows[ids, 5] <= 1)
                & (rows[ids, 6] < 0.02)
                & (rows[ids, 7] < 0.05)
            ]
            if not len(ids):
                raise ValueError(f"No passing {skill} contact against hold")
            values = rows[ids, 2]
        else:
            values = gap[ids]
        k = ids[np.argmin(abs(values - np.median(values)))]
        rows = tr[:, i, j, k]
        cam.azimuth = 99
        cam.lookat[:] = [*((rows[0, :2] + rows[0, 36:38]) * 0.5), 0.66]
        title = skill.replace("_", " ").capitalize()
        if skill == "right_knee":
            title += "   /   Derived from the kick chamber"
        caption = (
            "Retargeted with GigaBrain"
            if j == 2
            else f"SuperMimic + GigaBrain   /   Step {info['actors'][skill]['iteration']}"
        )
        duration = max(len(q) + 35, 130 if landed else 0)
        for t, row in enumerate(rows[:duration]):
            if landed:
                prior = tr[t, i, 1, k]
                label = (
                    "Existing right side kick"
                    if skill == "right_kick"
                    else "Existing skill"
                )
                yield pair(
                    view(m, d, renderer, cam, prior[:72]),
                    view(m, d, renderer, cam, row[:72]),
                    title,
                    label,
                    caption,
                    t,
                    f"Selected contact     •     Same start    {gap[k]:.2f} m     •     Forward impulse    {prior[73]:.2f} N·s   /   {row[73]:.2f} N·s",
                )
                continue
            # Only the left panel is a kinematic pose. Keep its G1 separate.
            pose = q[min(t, len(q) - 1)].copy()
            pose[0] -= 0.12
            blank = row[36:72].copy()
            blank[0] = 4.0
            left = view(m, d, renderer, cam, np.r_[pose, blank])
            right = view(m, d, renderer, cam, row[:72])
            image = pair(
                left,
                right,
                title,
                "Kinematic reference",
                caption,
                t,
                f"Stationary opponent command     •     Start gap    {gap[k]:.2f} m     •     Scored impulse    {row[73]:.2f} N·s     •     Peak    {row[78]:.0f} N",
            )
            if t == int(len(q) * 0.51):
                image.resize((864, 510)).save(output / (skill + ".jpg"), quality=92)
            yield image


def render(folder, output, level, original, landed):
    output.mkdir(parents=True, exist_ok=True)
    m = build_spec("boxing_agile").compile()
    d = mj.MjData(m)
    for i in range(m.ngeom):
        g = m.geom(i)
        if g.bodyid[0] == 0 and g.pos[1] < -1.42:
            g.rgba[3] = 0
        if g.name.endswith("_collision_cad"):
            g.rgba[:] = (
                [0.12, 0.85, 0.77, 1.0]
                if g.name.startswith("g1_0")
                else [0.44, 0.56, 1.0, 1.0]
            )
            if g.name == "g1_0/right_shin_collision_cad":
                g.rgba[:] = [1, 0.53, 0.085, 1]
    m.vis.global_.offwidth = W
    m.vis.global_.offheight = H
    cam = mj.MjvCamera()
    cam.distance = 2.36
    cam.elevation = -10
    with mj.Renderer(m, H, W) as renderer:
        if original:
            encode(
                output / "Knee-contact.mp4", replay_knee(original, m, d, renderer, cam)
            )
        if folder:
            name = ("contacts-" if landed else "") + level + ".mp4"
            encode(
                output / name,
                compare(folder, m, d, renderer, cam, level, output, landed),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--level", default="fitted")
    p.add_argument("--original", type=Path)
    p.add_argument("--landed", action="store_true")
    render(**vars(p.parse_args()))
