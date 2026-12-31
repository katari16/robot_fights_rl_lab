"""Runtime terrain primitives driven by sampled motion clips."""

from __future__ import annotations

from dataclasses import dataclass
import glob
import json
import os
from pathlib import Path
from typing import Any

import isaaclab.sim as sim_utils
import torch


@dataclass(frozen=True)
class MotionTerrainPrimitive:
    """One primitive loaded from a motion terrain annotation."""

    shape_type: str
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]
    params: dict[str, Any]


class MotionTerrainManager:
    """Build per-env terrain primitives from the current motion assignment.

    IsaacLab scenes are not well suited to changing only one env's primitive type
    or count at an episode reset. This manager rebuilds the primitive subtree for
    all envs at a synchronized boundary and leaves it untouched between those
    boundaries.
    """

    def __init__(self, env, config):
        self.env = env
        self.config = config
        self.enabled = bool(config.get("motion_terrain_enabled", False))
        self.terrain_root = str(config.get("motion_terrain_root", "data/data_terrain/terrain"))
        self.prim_root_name = str(config.get("motion_terrain_prim_root_name", "MotionTerrain"))
        self.size_scale = float(config.get("motion_terrain_size_scale", 1.0))
        self.size_is_half_extent = bool(config.get("motion_terrain_size_is_half_extent", True))
        self.position_scale = float(config.get("motion_terrain_position_scale", 1.0))
        self.quat_order = str(config.get("motion_terrain_quat_order", "wxyz")).lower()
        self.collision_enabled = bool(config.get("motion_terrain_collision_enabled", True))
        self.collision_filter_mode = str(
            config.get("motion_terrain_collision_filter_mode", "env_group")
        ).lower()
        self.randomize_friction = bool(config.get("motion_terrain_randomize_friction", False))
        self.static_friction_range = tuple(
            float(v) for v in config.get("motion_terrain_static_friction_range", [1.0, 1.0])
        )
        self.dynamic_friction_range = tuple(
            float(v) for v in config.get("motion_terrain_dynamic_friction_range", [1.0, 1.0])
        )
        self.restitution_range = tuple(
            float(v) for v in config.get("motion_terrain_restitution_range", [0.0, 0.0])
        )
        self.supported_shapes = {
            "box",
            "cuboid",
            "cube",
            "cylinder",
            "cone",
            "sphere",
        }
        self._terrain_indices: dict[str, dict[str, tuple[str, str]]] = {}
        self._primitive_cache: dict[
            tuple[str, str], list[MotionTerrainPrimitive]
        ] = {}
        self._last_num_primitives = 0
        self._last_num_terrain_envs = 0
        self._env_material_cache: dict[int, sim_utils.RigidBodyMaterialCfg] = {}


    def rebuild_from_motion_command(self, motion_command) -> None:
        """Rebuild all per-env terrain primitive subtrees for current motion_ids."""
        if not self.enabled:
            return

        motion_ids = motion_command.motion_ids.detach().cpu().tolist()
        motion_keys = motion_command.motion_lib.curr_motion_keys
        self._last_num_primitives = 0
        self._last_num_terrain_envs = 0

        for env_id, motion_id in enumerate(motion_ids):
            motion_key = motion_keys[int(motion_id)]
            terrain_root = motion_command.motion_lib.get_motion_terrain_root(
                motion_id
            )
            primitives = self._load_primitives_for_motion(
                motion_key,
                motion_command.motion_lib,
                terrain_root,
            )
            physics_material = self._sample_env_physics_material(env_id)
            self._rebuild_env_primitives(env_id, primitives, physics_material)
            if primitives:
                self._last_num_terrain_envs += 1
                self._last_num_primitives += len(primitives)

        print(  # noqa: T201
            "[MotionTerrain] rebuilt "
            f"{self._last_num_primitives} primitives for "
            f"{self._last_num_terrain_envs}/{len(motion_ids)} envs"
        )

    def _load_primitives_for_motion(
        self, motion_key: str, motion_lib, terrain_root: str
    ) -> list[MotionTerrainPrimitive]:
        cache_key = (terrain_root, motion_key)
        if cache_key in self._primitive_cache:
            return self._primitive_cache[cache_key]

        primitive_path, annotation_path = self._resolve_terrain_paths(
            motion_key,
            motion_lib,
            terrain_root,
        )
        if primitive_path is None or annotation_path is None:
            self._primitive_cache[cache_key] = []
            return []

        try:
            with open(primitive_path, encoding="utf-8") as f:
                raw_primitives = json.load(f)
        except Exception as exc:  # noqa: BLE001
            print(f"[MotionTerrain] failed to load {primitive_path}: {exc}")  # noqa: T201
            self._primitive_cache[cache_key] = []
            return []

        if not raw_primitives:
            self._primitive_cache[cache_key] = []
            return []

        primitives = [
            primitive
            for primitive in (
                self._parse_primitive(raw_primitive) for raw_primitive in raw_primitives
            )
            if primitive is not None
        ]
        self._primitive_cache[cache_key] = primitives
        return primitives

    def _resolve_terrain_paths(
        self, motion_key: str, motion_lib, terrain_root: str
    ) -> tuple[str | None, str | None]:
        motion_path = self._motion_path_from_lib(motion_key, motion_lib)
        candidates: list[Path] = []
        if motion_path is not None:
            motion_path = Path(motion_path)
            parts = motion_path.parts
            if "robot" in parts:
                robot_idx = parts.index("robot")
                rel_parts = parts[robot_idx + 1 :]
                if rel_parts:
                    stem = Path(*rel_parts).with_suffix("")
                    candidates.append(
                        Path(terrain_root) / f"{stem}_primitives.json"
                    )
            if "robot_filtered" in parts:
                robot_idx = parts.index("robot_filtered")
                rel_parts = parts[robot_idx + 1 :]
                if rel_parts:
                    stem = Path(*rel_parts).with_suffix("")
                    candidates.append(
                        Path(terrain_root) / f"{stem}_primitives.json"
                    )

        candidates.extend(
            Path(path)
            for path in self._terrain_index_for_motion(motion_key, terrain_root)
        )
        for primitive_path in candidates:
            annotation_path = primitive_path.with_name(
                primitive_path.name.replace("_primitives.json", "_annotation.json")
            )
            if primitive_path.is_file() and annotation_path.is_file():
                return str(primitive_path), str(annotation_path)
        return None, None

    def _terrain_index_for_motion(
        self, motion_key: str, terrain_root: str
    ) -> list[str]:
        if terrain_root not in self._terrain_indices:
            terrain_index = {}
            pattern = os.path.join(terrain_root, "**", "*_primitives.json")
            for primitive_path in glob.glob(pattern, recursive=True):
                name = os.path.basename(primitive_path)
                if not name.endswith("_primitives.json"):
                    continue
                key = name[: -len("_primitives.json")]
                annotation_path = os.path.join(
                    os.path.dirname(primitive_path), f"{key}_annotation.json"
                )
                if os.path.isfile(annotation_path):
                    terrain_index.setdefault(
                        key, (primitive_path, annotation_path)
                    )
            self._terrain_indices[terrain_root] = terrain_index

        motion_name = Path(motion_key).name
        indexed = self._terrain_indices[terrain_root].get(motion_name)
        return [indexed[0]] if indexed is not None else []

    def _motion_path_from_lib(self, motion_key: str, motion_lib) -> str | None:
        motion_data = getattr(motion_lib, "_motion_data_load", {}).get(motion_key, {})
        motion_path = motion_data.get("path") if isinstance(motion_data, dict) else None
        return motion_path if motion_path else None

    def _parse_primitive(self, raw_primitive: dict[str, Any]) -> MotionTerrainPrimitive | None:
        shape_type = str(
            raw_primitive.get("type", raw_primitive.get("shape", raw_primitive.get("part", "")))
        ).lower()
        shape_type = {"basic_box": "box"}.get(shape_type, shape_type)
        if shape_type not in self.supported_shapes:
            print(f"[MotionTerrain] unsupported primitive type: {shape_type}")  # noqa: T201
            return None

        position = raw_primitive.get("position", raw_primitive.get("offset", [0.0, 0.0, 0.0]))
        orientation = raw_primitive.get("orientation_quat", [1.0, 0.0, 0.0, 0.0])
        return MotionTerrainPrimitive(
            shape_type=shape_type,
            position=tuple(float(v) * self.position_scale for v in position[:3]),
            orientation=self._convert_quat(orientation),
            params=raw_primitive,
        )

    def _convert_quat(self, quat: list[float]) -> tuple[float, float, float, float]:
        values = [float(v) for v in quat[:4]]
        if self.quat_order == "wxyz":
            return tuple(values)
        if self.quat_order == "xyzw":
            x, y, z, w = values
            return (w, x, y, z)
        raise ValueError(f"Unsupported motion_terrain_quat_order: {self.quat_order}")

    def _rebuild_env_primitives(
        self,
        env_id: int,
        primitives: list[MotionTerrainPrimitive],
        physics_material: sim_utils.RigidBodyMaterialCfg,
    ) -> None:
        stage = sim_utils.get_current_stage()
        world_root_path = f"/World/{self.prim_root_name}"
        if not stage.GetPrimAtPath(world_root_path).IsValid():
            sim_utils.create_prim(world_root_path, prim_type="Xform")

        root_path = f"{world_root_path}/env_{env_id}"
        root_prim = stage.GetPrimAtPath(root_path)
        if root_prim.IsValid():
            self._clear_terrain_root(stage, root_prim)
        else:
            sim_utils.create_prim(root_path, prim_type="Xform")

        env_origin = self.env.scene.env_origins[env_id].detach().cpu().tolist()
        if self.collision_enabled:
            self._configure_collision_filtering(stage, root_path, env_id)
        for primitive_idx, primitive in enumerate(primitives):
            prim_path = f"{root_path}/primitive_{primitive_idx:03d}"
            if stage.GetPrimAtPath(prim_path).IsValid():
                stage.RemovePrim(prim_path)
            cfg = self._spawn_cfg_for_primitive(primitive, physics_material)
            spawn_fn = getattr(cfg.func, "__wrapped__", cfg.func)
            translation = tuple(primitive.position[i] + float(env_origin[i]) for i in range(3))
            spawn_fn(
                prim_path,
                cfg,
                translation=translation,
                orientation=primitive.orientation,
            )

    def _clear_terrain_root(self, stage, root_prim) -> None:
        for child in list(root_prim.GetChildren()):
            stage.RemovePrim(child.GetPath())

    def _configure_collision_filtering(self, stage, terrain_root_path: str, env_id: int) -> None:
        """Attach terrain to IsaacLab env collision filtering.

        IsaacLab only auto-filters collisions for prims under /World/envs/env_i.
        Dynamic motion terrain lives under /World/MotionTerrain/env_i, so we add
        it to the existing env collision group explicitly.
        """
        if self.collision_filter_mode in {"none", "false", "off"}:
            return

        env_group_path = f"/World/collisions/group{env_id}"
        env_group_prim = stage.GetPrimAtPath(env_group_path)
        if not env_group_prim.IsValid():
            return

        if self.collision_filter_mode in {"env_group", "env"}:
            self._add_to_collision_group_collection(env_group_prim, terrain_root_path)
            return

        if self.collision_filter_mode in {"terrain_group", "robot_only"}:
            self._configure_separate_terrain_collision_group(
                stage, terrain_root_path, env_group_path, env_id
            )
            return

        raise ValueError(
            "Unsupported motion_terrain_collision_filter_mode: "
            f"{self.collision_filter_mode}. Expected env_group, terrain_group, or none."
        )

    def _configure_separate_terrain_collision_group(
        self, stage, terrain_root_path: str, env_group_path: str, env_id: int
    ) -> None:
        """Create a terrain-only collision group for one env.

        With Isaac's inverted collision-group filter, this group only collides
        with the env group. It is not filtered with itself or the global ground
        group, so terrain-terrain and terrain-ground pairs are excluded.
        """
        from pxr import Sdf, Usd, UsdPhysics

        collision_root_path = "/World/collisions_motion_terrain"
        if not stage.GetPrimAtPath(collision_root_path).IsValid():
            sim_utils.create_prim(collision_root_path, prim_type="Scope")

        terrain_group_path = f"{collision_root_path}/group{env_id}"
        terrain_group = UsdPhysics.CollisionGroup.Define(stage, Sdf.Path(terrain_group_path))
        terrain_group_prim = terrain_group.GetPrim()
        collection_api = Usd.CollectionAPI.Apply(terrain_group_prim, "colliders")
        collection_api.CreateExpansionRuleAttr().Set("expandPrims")
        collection_api.CreateIncludesRel().SetTargets([Sdf.Path(terrain_root_path)])
        terrain_group.CreateFilteredGroupsRel().SetTargets([Sdf.Path(env_group_path)])

        env_group = UsdPhysics.CollisionGroup.Get(stage, Sdf.Path(env_group_path))
        env_group.CreateFilteredGroupsRel().AddTarget(Sdf.Path(terrain_group_path))

    @staticmethod
    def _add_to_collision_group_collection(group_prim, prim_path: str) -> None:
        from pxr import Sdf

        rel = group_prim.GetRelationship("collection:colliders:includes")
        if not rel:
            rel = group_prim.CreateRelationship("collection:colliders:includes")
        target = Sdf.Path(prim_path)
        if target not in rel.GetTargets():
            rel.AddTarget(target)

    def _sample_env_physics_material(self, env_id: int) -> sim_utils.RigidBodyMaterialCfg:
        if not self.randomize_friction and env_id in self._env_material_cache:
            return self._env_material_cache[env_id]

        def sample_range(bounds: tuple[float, float]) -> float:
            low, high = bounds
            if high <= low:
                return low
            value = torch.empty((), device=self.env.device).uniform_(low, high)
            return float(value.item())

        material = sim_utils.RigidBodyMaterialCfg(
            static_friction=sample_range(self.static_friction_range),
            dynamic_friction=sample_range(self.dynamic_friction_range),
            restitution=sample_range(self.restitution_range),
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
        )
        self._env_material_cache[env_id] = material
        return material

    def _spawn_cfg_for_primitive(
        self,
        primitive: MotionTerrainPrimitive,
        physics_material: sim_utils.RigidBodyMaterialCfg,
    ):
        material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.42, 0.36))
        collision_props = (
            sim_utils.CollisionPropertiesCfg(collision_enabled=True)
            if self.collision_enabled
            else None
        )
        physics_material = physics_material if self.collision_enabled else None

        if primitive.shape_type in {"box", "cuboid", "cube"}:
            size = primitive.params.get("size", [0.1, 0.1, 0.1])
            size = tuple(self._full_extent(float(v)) for v in size[:3])
            return sim_utils.CuboidCfg(
                size=size,
                collision_props=collision_props,
                physics_material=physics_material,
                visual_material=material,
            )

        if primitive.shape_type == "sphere":
            radius = float(primitive.params.get("radius", primitive.params.get("size", [0.1])[0]))
            return sim_utils.SphereCfg(
                radius=radius * self.size_scale,
                collision_props=collision_props,
                physics_material=physics_material,
                visual_material=material,
            )

        radius = float(
            primitive.params.get(
                "radius",
                primitive.params.get("size", [0.1, 0.1])[0],
            )
        )
        height = self._primitive_height(primitive.params)
        cfg_cls = sim_utils.CylinderCfg if primitive.shape_type == "cylinder" else sim_utils.ConeCfg
        return cfg_cls(
            radius=radius * self.size_scale,
            height=self._full_extent(height),
            axis="Z",
            collision_props=collision_props,
            physics_material=physics_material,
            visual_material=material,
        )

    def _full_extent(self, value: float) -> float:
        multiplier = 2.0 if self.size_is_half_extent else 1.0
        return value * multiplier * self.size_scale

    def _primitive_height(self, params: dict[str, Any]) -> float:
        if "height" in params:
            return float(params["height"])
        size = params.get("size", [0.1, 0.1])
        if isinstance(size, (list, tuple)):
            if len(size) >= 2:
                return float(size[1])
            if len(size) == 1:
                return float(size[0])
        return 0.1
