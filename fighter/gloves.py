"""Fit HoloBoxing's pinned glove geometry to GigaBrain's mode-15 G1."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

REVISION = "094fac0cd9f3a69ea8f65372c5ddef9836b4bffb"
BASE = f"https://huggingface.co/datasets/HorizonRobotics/HoloMotion_assets/resolve/{REVISION}/holoboxing/"
DIRECTORY = Path(__file__).parent / "models/holoboxing"
FILES = {
    "g1_boxing.urdf": (
        "29dof/g1_29dof_mode_15_boxing_gloves_red.urdf",
        "b9d1c59f62243fad1b97fee2d33eb51d48063172b023a30c49974ca026c8feb5",
    ),
    "left_boxing_glove.STL": (
        "mode15_boxing_meshes/left_boxing_glove.STL",
        "4dc4904dd59115b05bf83aa595ad383c1db6408cd9188c6847ecc308d799199e",
    ),
    "right_boxing_glove.STL": (
        "mode15_boxing_meshes/right_boxing_glove.STL",
        "9c280e1fa5c8304a700b18c36f67d2d52956f03a7f3eb75afe625383f5b94d63",
    ),
    "left_boxing_glove_collision.STL": (
        "mode15_boxing_meshes/left_boxing_glove_collision.STL",
        "987a6675f8a1294d46376d45a55117c3d47181b2ea30e2ea275efb2b2f5e4933",
    ),
    "right_boxing_glove_collision.STL": (
        "mode15_boxing_meshes/right_boxing_glove_collision.STL",
        "ada6ff95ade3a365e9731a227ea0d1a988d064796d55f128d40b35c903d93c14",
    ),
}


def download():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    for name, (relative, digest) in FILES.items():
        path = DIRECTORY / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            data = urlopen(BASE + relative, timeout=120).read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {name}")
            path.with_suffix(".partial").write_bytes(data)
            path.with_suffix(".partial").replace(path)
        print("Verified", name, flush=True)
    for name in ["README.md", "UNITREE_LICENSE"]:
        (DIRECTORY / name).write_bytes(urlopen(BASE + name, timeout=60).read())
    (DIRECTORY / "provenance.json").write_text(
        json.dumps(
            {
                "repository": "HorizonRobotics/HoloMotion_assets",
                "revision": REVISION,
                "files": FILES,
            },
            indent=2,
        )
        + "\n"
    )


@lru_cache(maxsize=1)
def assets():
    values = {}
    for name, (_, digest) in FILES.items():
        path = DIRECTORY / name
        if not path.exists():
            raise FileNotFoundError(
                "Run python -m fighter.gloves to fetch the boxing assets"
            )
        values[name] = path.read_bytes()
        if hashlib.sha256(values[name]).hexdigest() != digest:
            raise ValueError(f"Glove asset changed: {name}")
    return values


def fit(robot, player):
    """Change only end-effector geometry; preserve the checkpoint's dynamics."""
    source = assets()
    root = ET.fromstring(source["g1_boxing.urdf"])
    joints = {j.get("name"): j for j in root.findall("joint")}
    # The checkpoint's MJCF is already the mode-15 body. Do not substitute
    # the different rev-1 URDF also present in the GigaBrain source tree.
    for joint in robot.joints:
        if joint.name in joints:
            urdf = joints[joint.name]
            axis = urdf.find("axis")
            if axis is not None and not np.allclose(
                joint.axis, np.fromstring(axis.get("xyz"), sep=" ")
            ):
                raise ValueError(f"Boxing URDF joint axis differs: {joint.name}")
    for side in ["left", "right"]:
        mount = joints[f"{side}_hand_palm_joint"].find("origin")
        pos = np.fromstring(mount.get("xyz"), sep=" ")
        if not np.allclose(np.fromstring(mount.get("rpy"), sep=" "), 0):
            raise ValueError("Unexpected glove mount rotation")
        body = robot.body(f"{side}_wrist_yaw_link")
        for geom in list(body.geoms):
            if (
                geom.meshname == f"{side}_rubber_hand"
                or geom.name == f"{side}_hand_collision"
            ):
                robot.delete(geom)
        for suffix in ["", "_collision"]:
            mesh = f"{side}_boxing_glove{suffix}"
            file = mesh + ".STL"
            robot.assets[file] = source[file]
            robot.add_mesh(name=mesh, file=file)
        color = [0.85, 0.06, 0.10, 1] if player == 0 else [0.05, 0.25, 0.9, 1]
        body.add_geom(
            name=f"{side}_glove_visual",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=f"{side}_boxing_glove",
            pos=pos,
            rgba=color,
            contype=0,
            conaffinity=0,
            group=1,
        )
        body.add_geom(
            name=f"{side}_hand_collision",
            default=robot.find_default("collision"),
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=f"{side}_boxing_glove_collision",
            pos=pos,
            rgba=[*color[:3], 0.3],
        )


if __name__ == "__main__":
    download()
