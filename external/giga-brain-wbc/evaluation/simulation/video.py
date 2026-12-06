"""Render a Wbc benchmark state log over its reference playback interval."""

from __future__ import annotations
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

# These are the 14 G1 key bodies used by the benchmark tracking metrics.
REFERENCE_BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
REFERENCE_MARKER_RGBA = np.asarray((1.0, 0.0, 0.0, 1.0), dtype=np.float32)
REFERENCE_MARKER_RADIUS = 0.035


def _add_reference_markers(
    scene: mujoco.MjvScene,
    model: mujoco.MjModel,
    reference_data: mujoco.MjData,
) -> None:
    """Append red spheres at the reference bodies' own global positions."""
    for body_name in REFERENCE_BODY_NAMES:
        body_id = model.body(body_name).id
        if scene.ngeom >= scene.maxgeom:
            raise RuntimeError("MuJoCo scene ran out of geometry slots while adding reference markers")
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.asarray((REFERENCE_MARKER_RADIUS, 0.0, 0.0), dtype=np.float32),
            pos=reference_data.xpos[body_id],
            mat=np.eye(3, dtype=np.float32).reshape(-1),
            rgba=REFERENCE_MARKER_RGBA,
        )
        scene.ngeom += 1


def render_video(
    sim_log: Path,
    model_path: Path,
    output_path: Path,
    fps: int = 50,
    width: int = 640,
    height: int = 480,
    model: mujoco.MjModel | None = None,
) -> int:
    sim = np.load(sim_log, allow_pickle=True)
    qpos = np.asarray(sim["qpos"])
    model = mujoco.MjModel.from_xml_path(str(model_path)) if model is None else model
    data = mujoco.MjData(model)
    reference_qpos = np.asarray(sim["reference_qpos"], dtype=np.float64) if "reference_qpos" in sim.files else None
    if reference_qpos is not None:
        if reference_qpos.shape != (len(qpos), model.nq):
            raise ValueError("reference_qpos must have shape " f"{(len(qpos), model.nq)}, got {reference_qpos.shape}")
    reference_data = mujoco.MjData(model) if reference_qpos is not None else None
    renderer = mujoco.Renderer(model, width=width, height=height)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = model.body("pelvis").id
    camera.distance = 2.0
    camera.azimuth = 90.0
    camera.elevation = -20.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            str(output_path),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for frame_index, state_qpos in enumerate(qpos):
            data.qpos[:] = state_qpos
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            if reference_data is not None:
                reference_data.qpos[:] = reference_qpos[frame_index]
                mujoco.mj_forward(model, reference_data)
                _add_reference_markers(renderer.scene, model, reference_data)
            frame = renderer.render()
            encoder.stdin.write(frame.tobytes())
    finally:
        encoder.stdin.close()
        return_code = encoder.wait()
        renderer.close()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {return_code}")
    return len(qpos)
