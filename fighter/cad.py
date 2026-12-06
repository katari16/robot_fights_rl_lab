"""Pinned Unitree mode-15 CAD and conservative convex fighting contact shells."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).parent
DIRECTORY = ROOT / "models/official_g1"
SOURCE = json.loads((ROOT / "unitree_mode15_source.json").read_text())
BASE = f"https://raw.githubusercontent.com/{SOURCE['repository']}/{SOURCE['revision']}/"


def blob_sha(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def files():
    yield "LICENSE", "LICENSE", "6dfdadaa90baa4f7bea7400d3c4e8b9c784ae37f"
    yield "mode15.urdf", SOURCE["urdf"]["path"], SOURCE["urdf"]["git_blob_sha1"]
    for name, sha in SOURCE["meshes"].items():
        yield name, "robots/g1_description/meshes/" + name, sha


def download():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    for name, relative, sha in files():
        path = DIRECTORY / name
        if not path.exists() or blob_sha(path.read_bytes()) != sha:
            data = urlopen(BASE + relative, timeout=120).read()
            if blob_sha(data) != sha:
                raise ValueError(f"Unitree asset checksum mismatch: {name}")
            temporary = path.with_suffix(".partial")
            temporary.write_bytes(data)
            temporary.replace(path)
        print("Verified", name, flush=True)


@lru_cache(maxsize=1)
def assets():
    result = {}
    for name, _, sha in files():
        path = DIRECTORY / name
        if not path.exists():
            raise FileNotFoundError("Run python -m fighter.cad to fetch mode-15 CAD")
        result[name] = path.read_bytes()
        if blob_sha(result[name]) != sha:
            raise ValueError(f"Unitree asset changed: {name}")
    return result


def origin(node):
    value = node.find("origin")
    xyz = (
        np.zeros(3)
        if value is None
        else np.fromstring(value.get("xyz", "0 0 0"), sep=" ")
    )
    rpy = (
        np.zeros(3)
        if value is None
        else np.fromstring(value.get("rpy", "0 0 0"), sep=" ")
    )
    return xyz, Rotation.from_euler("xyz", rpy)


def stl_vertices(data):
    count = int.from_bytes(data[80:84], "little")
    if len(data) != 84 + 50 * count:
        raise ValueError("Expected binary Unitree STL")
    triangles = np.frombuffer(
        data,
        dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
        offset=84,
    )
    return np.unique(triangles["v"].reshape(-1, 3).astype(float), axis=0)


@lru_cache(maxsize=40)
def shell(filename):
    points = stl_vertices(assets()[filename])
    # Supporting half-spaces enclose the CAD. Unlike vertex decimation, they do
    # not cut into the surface. Concavities are intentionally convexified.
    k = np.arange(122)
    z = 1 - 2 * (k + 0.5) / len(k)
    phi = k * np.pi * (3 - np.sqrt(5))
    radius = np.sqrt(1 - z * z)
    directions = np.vstack(
        (np.c_[radius * np.cos(phi), radius * np.sin(phi), z], np.eye(3), -np.eye(3))
    )
    center = points.mean(axis=0)
    # Sample support excess, not a Hausdorff or concavity error claim.
    audit_dirs = np.random.default_rng(15).normal(size=(2048, 3))
    audit_dirs /= np.linalg.norm(audit_dirs, axis=1, keepdims=True)
    original_hull = points[ConvexHull(points).vertices]
    reference = (original_hull @ audit_dirs.T).max(axis=0)
    for iteration in range(9):
        support = (original_hull - center) @ directions.T
        bounds = support.max(axis=0) + 1e-7
        vertices = (
            HalfspaceIntersection(np.c_[directions, -bounds], np.zeros(3)).intersections
            + center
        )
        excess = (vertices @ audit_dirs.T).max(axis=0) - reference
        if excess.max() <= 0.005:
            break
        directions = np.vstack((directions, audit_dirs[np.argsort(excess)[-16:]]))
        directions = np.unique(directions, axis=0)
    if excess.max() > 0.005:
        raise ValueError(f"CAD shell approximation exceeds 5 mm: {filename}")
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    normal = np.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]],
        vertices[faces[:, 2]] - vertices[faces[:, 0]],
    )
    inward = np.sum(normal * hull.equations[:, :3], axis=1) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    return (
        vertices,
        faces,
        {
            "cad_vertices": len(points),
            "contact_vertices": len(vertices),
            "contact_triangles": len(faces),
            "max_sampled_support_excess_m": float(excess.max()),
            "max_cad_halfspace_violation_m": float((support - bounds).max()),
        },
    )


def fit(robot, player):
    root = ET.fromstring(assets()["mode15.urdf"])
    links = {link.get("name"): link for link in root.findall("link")}
    joints = {joint.find("child").get("link"): joint for joint in root.findall("joint")}
    # Compare complete joint frames, not just joint names/axes.
    compiled = robot.compile()
    for joint in root.findall("joint"):
        if joint.get("type") == "fixed":
            continue
        name = joint.get("name")
        body = compiled.body(joint.find("child").get("link"))
        if compiled.body(int(body.parentid[0])).name != joint.find("parent").get(
            "link"
        ):
            raise ValueError(f"Unitree/GigaBrain joint parent differs: {name}")
        xyz, rotation = origin(joint)
        if (
            not np.allclose(body.pos, xyz, atol=1e-6)
            or not np.allclose(
                Rotation.from_quat(body.quat[[1, 2, 3, 0]]).as_matrix(),
                rotation.as_matrix(),
                atol=1e-5,
            )
            or not np.allclose(
                compiled.joint(name).axis,
                np.fromstring(joint.find("axis").get("xyz"), sep=" "),
            )
        ):
            raise ValueError(f"Unitree/GigaBrain joint frame differs: {name}")
        limit = joint.find("limit")
        pinned_limits = json.loads((ROOT / "mode15_limits.json").read_text())["joints"][
            name
        ]
        for parameter in ("lower", "upper", "effort", "velocity"):
            if not np.isclose(float(limit.get(parameter)), pinned_limits[parameter]):
                raise ValueError(f"Mode 15 {parameter} differs: {name}")
        if not np.allclose(
            compiled.joint(name).range,
            [float(limit.get("lower")), float(limit.get("upper"))],
        ):
            raise ValueError(f"Unitree/GigaBrain joint limits differ: {name}")
    # Released proxies continue to define explicit foot and self-contact pairs.
    # Only the CAD shells/gloves participate in opponent/ring contact.
    for geom in robot.geoms:
        if "collision" in geom.name and "hand_collision" not in geom.name:
            geom.contype = geom.conaffinity = 0
            geom.group = 5
    report = {}
    for name, link in links.items():
        visual = link.find("visual")
        mesh = None if visual is None else visual.find("geometry/mesh")
        if mesh is None or "rubber_hand" in mesh.get("filename"):
            continue
        filename = Path(mesh.get("filename")).name
        body_name = name
        xyz, rotation = origin(visual)
        # Fixed head/logo bodies are fused into the checkpoint's torso.
        while robot.body(body_name) is None:
            joint = joints[body_name]
            if joint.get("type") != "fixed":
                raise ValueError(f"Missing articulated CAD body: {body_name}")
            offset, turn = origin(joint)
            xyz, rotation = offset + turn.apply(xyz), turn * rotation
            body_name = joint.find("parent").get("link")
        body = robot.body(body_name)
        # Replace corresponding display meshes too (notably the old pelvis).
        if name == "pelvis":
            for geom in list(body.geoms):
                if geom.meshname in ("pelvis", "pelvis_contour_link"):
                    robot.delete(geom)
            robot.assets[filename] = assets()[filename]
            robot.add_mesh(name="mode15_pelvis_visual", file=filename)
            body.add_geom(
                name="mode15_pelvis_visual",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname="mode15_pelvis_visual",
                contype=0,
                conaffinity=0,
                group=2,
                rgba=[0.2, 0.2, 0.2, 1],
            )
        vertices, faces, audit = shell(filename)
        mesh_name = "cad_" + name
        robot.add_mesh(
            name=mesh_name, uservert=vertices.ravel(), userface=faces.ravel()
        )
        role = {"pelvis": "pelvis", "torso_link": "torso"}.get(name, name)
        for side in ("left", "right"):
            role = role.replace(f"{side}_ankle_roll_link", f"{side}_foot").replace(
                f"{side}_knee_link", f"{side}_shin"
            )
        body.add_geom(
            name=f"{role}_collision_cad",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh_name,
            pos=xyz,
            quat=rotation.as_quat()[[3, 0, 1, 2]],
            density=0,
            group=3,
            contype=2 << player,
            conaffinity=(4 >> player) | 8,
            condim=3,
            friction=[0.6, 0.005, 0.0001],
            solref=[0.02, 1],
            rgba=[0.2, 0.8, 0.6, 0.4],
        )
        report[name] = {"mesh": filename, **audit}
    return report


if __name__ == "__main__":
    download()
