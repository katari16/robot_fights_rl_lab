"""Load static, collidable MuJoCo terrain primitives from JSON."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

_GEOM_TYPES = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "ellipsoid": mujoco.mjtGeom.mjGEOM_ELLIPSOID,
}


def _vector(
    value: Any,
    length: int,
    label: str,
    *,
    positive: bool = False,
) -> np.ndarray:
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{label} must be an array of {length} numbers")
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be an array of {length} numbers") from exc
    if array.shape != (length,):
        raise ValueError(f"{label} must have length {length}, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label} contains NaN or infinite values")
    if positive and np.any(array <= 0):
        raise ValueError(f"{label} values must all be positive")
    return array


def _mujoco_size(geom_type: str, size: Any, label: str) -> np.ndarray:
    """Convert user-facing full dimensions to MuJoCo's size convention."""
    if geom_type == "box":
        # JSON: full x/y/z dimensions. MuJoCo: half extents.
        return _vector(size, 3, label, positive=True) / 2.0
    if geom_type == "sphere":
        radius = _vector(size, 1, label, positive=True)[0]
        return np.array([radius, 0.0, 0.0])
    if geom_type in {"cylinder", "capsule"}:
        # JSON: radius and full axial length. MuJoCo: radius and half-length.
        radius, length = _vector(size, 2, label, positive=True)
        return np.array([radius, length / 2.0, 0.0])
    if geom_type == "ellipsoid":
        # MuJoCo ellipsoid size is already expressed as three radii.
        return _vector(size, 3, label, positive=True)
    raise ValueError(f"{label}: unsupported geometry type {geom_type!r}")


def _quaternion_wxyz(item: Mapping[str, Any], label: str) -> np.ndarray:
    orientation_keys = [
        key for key in ("quaternion_wxyz", "euler_deg", "euler_rad") if key in item
    ]
    if len(orientation_keys) > 1:
        raise ValueError(
            f"{label} may specify only one of quaternion_wxyz, euler_deg, or euler_rad"
        )
    if not orientation_keys:
        return np.array([1.0, 0.0, 0.0, 0.0])

    key = orientation_keys[0]
    if key == "quaternion_wxyz":
        quat = _vector(item[key], 4, f"{label}.{key}")
        norm = np.linalg.norm(quat)
        if norm < 1e-8:
            raise ValueError(f"{label}.{key} must not be a zero quaternion")
        return quat / norm

    euler = _vector(item[key], 3, f"{label}.{key}")
    quat_xyzw = Rotation.from_euler("xyz", euler, degrees=key == "euler_deg").as_quat()
    return quat_xyzw[[3, 0, 1, 2]]


def load_terrain_config(path: Path) -> Mapping[str, Any]:
    try:
        with path.open(encoding="utf-8") as file:
            config = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid terrain JSON in {path}: line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc
    if not isinstance(config, Mapping):
        raise ValueError(f"terrain config {path} must contain a JSON object")
    return config


def add_terrain_geometries(
    spec: mujoco.MjSpec,
    config: Mapping[str, Any],
    *,
    source: str = "<terrain config>",
) -> list[str]:
    """Add enabled terrain geoms to the world body and return their names."""
    if not config.get("enabled", True):
        return []

    ground_name = config.get("ground_geom", "floor")
    if not isinstance(ground_name, str) or not ground_name:
        raise ValueError(f"{source}.ground_geom must be a non-empty string")
    ground = spec.geom(ground_name)
    if ground is None:
        raise ValueError(f"{source}: ground geom {ground_name!r} does not exist in the scene")

    geometries = config.get("geometries", [])
    if isinstance(geometries, (str, bytes)) or not isinstance(geometries, Sequence):
        raise ValueError(f"{source}.geometries must be an array")
    default_rgba = _vector(
        config.get("default_rgba", [0.45, 0.45, 0.45, 1.0]),
        4,
        f"{source}.default_rgba",
    )

    # Some G1 scenes disable collision
    # bitmasks on every robot geom and rely exclusively on explicit contact
    # pairs against the floor. Remember those pairs before adding terrain so
    # each terrain geom can inherit the same robot collision allow-list.
    ground_pairs = [
        pair
        for pair in spec.pairs
        if pair.geomname1 == ground_name or pair.geomname2 == ground_name
    ]
    ground_paired_geom_names = {
        pair.geomname2 if pair.geomname1 == ground_name else pair.geomname1
        for pair in ground_pairs
    }
    extra_explicit_geom_names: list[str] = []
    if config.get("pair_all_explicit_geoms", False):
        explicit_geom_names = {
            geom_name
            for pair in spec.pairs
            for geom_name in (pair.geomname1, pair.geomname2)
            if geom_name != ground_name
        }
        extra_explicit_geom_names = sorted(
            explicit_geom_names - ground_paired_geom_names
        )

    added_names: list[str] = []
    for index, item in enumerate(geometries):
        label = f"{source}.geometries[{index}]"
        if not isinstance(item, Mapping):
            raise ValueError(f"{label} must be an object")
        if not item.get("enabled", True):
            continue

        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{label}.name must be a non-empty string")
        if spec.geom(name) is not None:
            raise ValueError(f"{label}.name {name!r} already exists in the MuJoCo scene")

        geom_type = item.get("type")
        if not isinstance(geom_type, str):
            raise ValueError(f"{label}.type must be one of {', '.join(_GEOM_TYPES)}")
        geom_type = geom_type.lower()
        if geom_type not in _GEOM_TYPES:
            raise ValueError(
                f"{label}.type {geom_type!r} is unsupported; "
                f"expected one of {', '.join(_GEOM_TYPES)}"
            )

        size = _mujoco_size(geom_type, item.get("size"), f"{label}.size")
        position = _vector(item.get("position", [0.0, 0.0, 0.0]), 3, f"{label}.position")
        quaternion = _quaternion_wxyz(item, label)
        rgba = _vector(item.get("rgba", default_rgba), 4, f"{label}.rgba")
        if np.any((rgba < 0.0) | (rgba > 1.0)):
            raise ValueError(f"{label}.rgba values must be in [0, 1]")

        # A geom attached directly to worldbody is static. Copy the ground's
        # complete contact surface settings; in particular, the three MuJoCo
        # friction coefficients are exactly the same as the floor's.
        spec.worldbody.add_geom(
            name=name,
            type=_GEOM_TYPES[geom_type],
            size=size,
            pos=position,
            quat=quaternion,
            rgba=rgba,
            friction=np.array(ground.friction),
            condim=ground.condim,
            priority=ground.priority,
            solmix=ground.solmix,
            solref=np.array(ground.solref),
            solimp=np.array(ground.solimp),
            margin=ground.margin,
            gap=ground.gap,
            contype=ground.contype,
            conaffinity=ground.conaffinity,
        )
        added_names.append(name)

        for pair_index, pair in enumerate(ground_pairs):
            geomname1 = name if pair.geomname1 == ground_name else pair.geomname1
            geomname2 = name if pair.geomname2 == ground_name else pair.geomname2
            spec.add_pair(
                name=f"{name}__ground_pair_{pair_index:03d}",
                geomname1=geomname1,
                geomname2=geomname2,
                condim=pair.condim,
                solref=np.array(pair.solref),
                solreffriction=np.array(pair.solreffriction),
                solimp=np.array(pair.solimp),
                margin=pair.margin,
                gap=pair.gap,
                friction=np.array(pair.friction),
            )

        # A few G1 collision proxies are used only by robot self-collision
        # pairs, so they have no floor pair to clone. Terrain obstacles can be
        # approached from the side, unlike an infinite floor; pair those
        # remaining proxies explicitly to provide literal whole-body coverage.
        for pair_index, robot_geom_name in enumerate(extra_explicit_geom_names):
            ground_friction = np.asarray(ground.friction)
            spec.add_pair(
                name=f"{name}__extra_pair_{pair_index:03d}",
                geomname1=name,
                geomname2=robot_geom_name,
                condim=ground.condim,
                solref=np.array(ground.solref),
                solimp=np.array(ground.solimp),
                margin=ground.margin,
                gap=ground.gap,
                friction=np.asarray(
                    [
                        ground_friction[0],
                        ground_friction[0],
                        ground_friction[1],
                        ground_friction[2],
                        ground_friction[2],
                    ]
                ),
            )

    return added_names


def load_model_with_terrain(
    scene_path: Path,
    terrain_config_path: Path | None,
) -> tuple[mujoco.MjModel, list[str], str]:
    """Compile a scene and return its model, terrain names, and expanded XML."""
    spec = mujoco.MjSpec.from_file(str(scene_path))
    names: list[str] = []
    if terrain_config_path is not None:
        if not terrain_config_path.is_file():
            raise FileNotFoundError(f"terrain config does not exist: {terrain_config_path}")
        config = load_terrain_config(terrain_config_path)
        if not config.get("enabled", True):
            print(f"[Terrain] disabled by {terrain_config_path}")
        else:
            names = add_terrain_geometries(spec, config, source=str(terrain_config_path))

    # Keep the expanded XML alongside the compiled model. mj_saveLastXML()
    # cannot be used here because MjSpec.compile() intentionally does not set
    # MuJoCo's process-global "last loaded XML" state.
    expanded_xml = spec.to_xml()
    model = spec.compile()
    if terrain_config_path is not None and names:
        print(
            f"[Terrain] loaded {len(names)} collidable geom(s) from {terrain_config_path}: "
            f"{', '.join(names)}"
        )
    return model, names, expanded_xml
