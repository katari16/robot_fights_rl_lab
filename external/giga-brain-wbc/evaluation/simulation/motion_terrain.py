"""Resolve SEED motion sidecars and add their static primitives to MuJoCo."""

from __future__ import annotations
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from deploy.unitree_g1.runtime.simulation.terrain_loader import add_terrain_geometries


def resolve_terrain_sidecar(terrain_root: Path, motion_source: Path) -> Path:
    """Find one exact motion sidecar recursively, preferring primitives JSON."""
    terrain_root = terrain_root.expanduser().resolve()
    if not terrain_root.is_dir():
        raise FileNotFoundError(f"terrain root does not exist: {terrain_root}")
    stem = motion_source.stem
    for suffix in ("_primitives.json", "_annotation.json"):
        matches = sorted(terrain_root.rglob(f"{stem}{suffix}"))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise RuntimeError(f"Multiple terrain files named {stem}{suffix} under {terrain_root}: {matches}")
    raise FileNotFoundError(f"No {stem}_primitives.json or {stem}_annotation.json under {terrain_root}")


def _vector(value, length: int, label: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (length,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must contain {length} finite numbers")
    return array


def _compose_wxyz(left, right) -> list[float]:
    left_xyzw = _vector(left, 4, "transform.orientation_quat")[[1, 2, 3, 0]]
    right_xyzw = _vector(right, 4, "component.orientation_quat")[[1, 2, 3, 0]]
    result = (Rotation.from_quat(left_xyzw) * Rotation.from_quat(right_xyzw)).as_quat()
    return result[[3, 0, 1, 2]].tolist()


def _primitive_geometries(raw: object, source: Path) -> list[dict]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError(f"{source} must contain a JSON array")
    geometries = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"{source}[{index}] must be an object")
        geom_type = str(item.get("type", item.get("shape", item.get("part", "")))).lower()
        geom_type = {"basic_box": "box", "cuboid": "box", "cube": "box"}.get(geom_type, geom_type)
        size = _vector(item.get("size"), 3, f"{source}[{index}].size")
        if geom_type == "box":
            # SEED primitives store box half extents; the generic loader accepts
            # user-facing full dimensions and converts them back for MuJoCo.
            size = 2.0 * size
        geometries.append(
            {
                "name": f"motion_terrain_{index:03d}",
                "type": geom_type,
                "size": size.tolist(),
                "position": item.get("position", item.get("offset", [0.0, 0.0, 0.0])),
                "quaternion_wxyz": item.get("orientation_quat", item.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])),
            }
        )
    if not geometries:
        raise ValueError(f"{source} contains no terrain primitives")
    return geometries


def _annotation_geometries(raw: object, source: Path) -> list[dict]:
    if not isinstance(raw, Mapping) or not isinstance(raw.get("annotations"), Sequence):
        raise ValueError(f"{source} must contain an annotations array")
    geometries = []
    for annotation_index, annotation in enumerate(raw["annotations"]):
        transform = annotation.get("transform", {})
        transform_position = _vector(
            transform.get("position", [0.0, 0.0, 0.0]),
            3,
            f"{source}.annotations[{annotation_index}].transform.position",
        )
        transform_quat = transform.get("orientation_quat", [1.0, 0.0, 0.0, 0.0])
        transform_rotation = Rotation.from_quat(_vector(transform_quat, 4, "transform.orientation_quat")[[1, 2, 3, 0]])
        scale = float(transform.get("scale", 1.0))
        for component_index, component in enumerate(annotation.get("components", [])):
            geom_type = str(component.get("shape", component.get("role", ""))).lower()
            geom_type = {"basic_box": "box", "cuboid": "box", "cube": "box"}.get(geom_type, geom_type)
            offset = _vector(
                component.get("offset", [0.0, 0.0, 0.0]),
                3,
                f"{source}.annotations[{annotation_index}].components[{component_index}].offset",
            )
            position = transform_position + transform_rotation.apply(offset * scale)
            component_quat = component.get("orientation_quat", [1.0, 0.0, 0.0, 0.0])
            geometries.append(
                {
                    "name": f"motion_terrain_{len(geometries):03d}",
                    "type": geom_type,
                    "size": (_vector(component.get("size"), 3, "component.size") * scale).tolist(),
                    "position": position.tolist(),
                    "quaternion_wxyz": _compose_wxyz(transform_quat, component_quat),
                }
            )
    if not geometries:
        raise ValueError(f"{source} contains no terrain components")
    return geometries


def load_motion_terrain_geometries(sidecar: Path) -> list[dict]:
    with sidecar.open(encoding="utf-8") as file:
        raw = json.load(file)
    if sidecar.name.endswith("_primitives.json"):
        return _primitive_geometries(raw, sidecar)
    if sidecar.name.endswith("_annotation.json"):
        return _annotation_geometries(raw, sidecar)
    raise ValueError(f"Unsupported terrain sidecar name: {sidecar}")


def model_with_motion_terrain(
    scene_path: Path,
    terrain_root: Path | None,
    motion_source: Path,
) -> tuple[mujoco.MjModel, Path | None, list[str]]:
    """Compile the base scene, optionally adding the motion's static terrain."""
    if terrain_root is None:
        return mujoco.MjModel.from_xml_path(str(scene_path)), None, []
    sidecar = resolve_terrain_sidecar(terrain_root, motion_source)
    geometries = load_motion_terrain_geometries(sidecar)
    spec = mujoco.MjSpec.from_file(str(scene_path))
    names = add_terrain_geometries(
        spec,
        {
            "enabled": True,
            "ground_geom": "floor",
            "pair_all_explicit_geoms": True,
            "default_rgba": [0.48, 0.40, 0.28, 1.0],
            "geometries": geometries,
        },
        source=str(sidecar),
    )
    return spec.compile(), sidecar, names
