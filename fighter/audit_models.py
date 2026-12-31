"""Write a CAD provenance audit and a visual comparison of contact geometry."""

import os

os.environ["MUJOCO_GL"] = "egl"
from fighter.model import build_spec, nominal
from fighter.cad import shell, SOURCE
from pathlib import Path
import json
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    out = Path("docs/results/fighter")
    out.mkdir(parents=True, exist_ok=True)
    report = {
        name: shell(name)[2] for name in SOURCE["meshes"] if "rubber_hand" not in name
    }
    (out / "mode15-cad-audit.json").write_text(
        json.dumps({"source": SOURCE, "shells": report}, indent=2) + "\n"
    )
    canvas = Image.new("RGB", (1800, 720), "#edf2f5")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=24)
    for i, (variant, mode, label) in enumerate(
        [
            ("boxing", "collision", "Previous contact proxies"),
            ("boxing_agile", "collision", "Unitree CAD contact shells"),
            ("boxing_agile", "visual", "Mode 15 with boxing gloves"),
        ]
    ):
        m = build_spec(variant).compile()
        d = mujoco.MjData(m)
        for j in range(2):
            d.qpos[36 * j : 36 * j + 36] = nominal()
            d.qpos[36 * j] = -1.05 if j == 0 else 1.05
        mujoco.mj_forward(m, d)
        for g in range(m.ngeom):
            if not m.body(m.geom_bodyid[g]).name.startswith("g1_0/"):
                m.geom_rgba[g, 3] = 0
            elif "collision" in m.geom(g).name:
                m.geom_rgba[g] = [0.12, 0.65, 0.55, 1]
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [-1.05, 0, 0.7]
        camera.distance = 2.2
        camera.azimuth = 22
        camera.elevation = -8
        option = mujoco.MjvOption()
        option.geomgroup[:] = (
            [1, 1, 1, 0, 0, 0] if mode == "visual" else [0, 0, 0, 1, 1, 0]
        )
        with mujoco.Renderer(m, 650, 600) as renderer:
            renderer.update_scene(d, camera, scene_option=option)
            canvas.paste(Image.fromarray(renderer.render()), (600 * i, 50))
        draw.text((600 * i + 20, 15), label, font=font, fill="#172c3c")
    canvas.save("docs/assets/g1-mode15-collision-comparison.jpg")
    print(
        "shells",
        len(report),
        "max vertices",
        max(v["contact_vertices"] for v in report.values()),
        "worst support excess",
        max(v["max_sampled_support_excess_m"] for v in report.values()),
    )


if __name__ == "__main__":
    main()
