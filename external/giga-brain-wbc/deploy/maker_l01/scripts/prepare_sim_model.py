#!/usr/bin/env python3
"""Build a MuJoCo-compatible copy of a model with oversized visual STL meshes."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import struct
import xml.etree.ElementTree as ET


MAX_FACES = 190_000  # MuJoCo rejects STL meshes with more than 200,000 faces.
STL_HEADER_BYTES = 84
STL_FACE_BYTES = 50


def split_stl(source: Path, destination: Path) -> list[str]:
    with source.open("rb") as mesh:
        header = mesh.read(STL_HEADER_BYTES)
        if len(header) != STL_HEADER_BYTES:
            raise ValueError(f"invalid STL header: {source}")
        count = struct.unpack_from("<I", header, 80)[0]
        if source.stat().st_size != STL_HEADER_BYTES + count * STL_FACE_BYTES:
            raise ValueError(f"invalid binary STL size: {source}")
        if count <= MAX_FACES:
            return []

        names = []
        for index, start in enumerate(range(0, count, MAX_FACES)):
            faces = min(MAX_FACES, count - start)
            name = f"{source.stem}_sim_part_{index}.stl"
            with (destination / name).open("wb") as part:
                part.write(header[:80] + struct.pack("<I", faces))
                for _ in range(faces):
                    part.write(mesh.read(STL_FACE_BYTES))
            names.append(name)
        return names


def prepare(source: Path, destination: Path) -> Path:
    tree = ET.parse(source)
    root = tree.getroot()
    assets = root.find("asset")
    if assets is None:
        raise ValueError(f"model has no asset section: {source}")

    sensor = root.find("sensor")
    if sensor is not None:
        for include in list(sensor.findall("include")):
            if include.get("file") in (
                "sensors/body_depth_camera_sensor.xml",
                "sensors/head_depth_camera_sensor.xml",
            ):
                sensor.remove(include)

    compiler = root.find("compiler")
    mesh_relative = compiler.get("meshdir", "") if compiler is not None else ""
    destination.mkdir(parents=True, exist_ok=True)
    mesh_dir = (destination / mesh_relative).resolve()
    mesh_dir.mkdir(parents=True, exist_ok=True)
    source_mesh_dir = (source.parent / mesh_relative).resolve()
    for mesh in assets.findall("mesh"):
        filename = mesh.get("file")
        if not filename:
            continue
        original = source_mesh_dir / filename
        if not original.is_file():
            raise FileNotFoundError(original)
        linked = mesh_dir / filename
        if not linked.exists():
            linked.symlink_to(original.resolve())

        parts = split_stl(original, mesh_dir)
        if not parts:
            continue
        name = mesh.get("name")
        if not name:
            raise ValueError(f"unnamed oversized mesh: {original}")
        position = list(assets).index(mesh)
        assets.remove(mesh)
        for index, filename_part in enumerate(parts):
            replacement = copy.deepcopy(mesh)
            replacement.set("name", f"{name}_sim_part_{index}")
            replacement.set("file", filename_part)
            assets.insert(position + index, replacement)

        for body in root.iter():
            for geom in list(body.findall("geom")):
                if geom.get("mesh") != name:
                    continue
                position = list(body).index(geom)
                body.remove(geom)
                for index in range(len(parts)):
                    replacement = copy.deepcopy(geom)
                    replacement.set("mesh", f"{name}_sim_part_{index}")
                    if replacement.get("name"):
                        replacement.set("name", f"{replacement.get('name')}_sim_part_{index}")
                    body.insert(position + index, replacement)

    sensors = destination / "sensors"
    if (source.parent / "sensors").is_dir() and not sensors.exists():
        sensors.symlink_to((source.parent / "sensors").resolve(), target_is_directory=True)
    target = destination / source.name
    tree.write(target, encoding="unicode")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(prepare(args.source.resolve(), args.destination.resolve()))
