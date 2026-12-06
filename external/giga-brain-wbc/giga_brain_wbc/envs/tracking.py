from __future__ import annotations

import dataclasses
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
import isaaclab.sim as sim_utils
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from giga_brain_wbc.envs import terrain
from giga_brain_wbc.envs.robots import g1
from giga_brain_wbc.learning.utils import common

@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    def __init__(self, config, **kwargs):  # noqa: ARG002
        super().__init__()

        self.num_envs = config.get("num_envs", 4096)

        self.env_spacing = config.get("env_spacing", 2.5)

        # Allow config to override replicate_physics (default True)
        # Set to False for per-environment randomization (e.g., table size)
        self.replicate_physics = config.get("replicate_physics", True)

        self.eval_camera = None
        if config.get("render_results", False):
            self.eval_camera = CameraCfg(
                prim_path="/World/envs/env_.*/eval_camera",
                offset=CameraCfg.OffsetCfg(
                    pos=(0, 0, 0), rot=(1, 0, 0, 0), convention="world"
                ),
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=5.0,
                    focus_distance=50.0,
                    horizontal_aperture=5,
                    clipping_range=(0.1, 20.0),
                ),
                width=config.get("render_width", 1920),
                height=config.get("render_height", 1080),
            )

        # ground terrain
        terrain_type = config.get("terrain_type", "plane")
        if terrain_type == "plane":
            self.terrain = TerrainImporterCfg(
                prim_path="/World/ground",
                terrain_type="plane",
                collision_group=-1,
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    friction_combine_mode="multiply",
                    restitution_combine_mode="multiply",
                    static_friction=1.0,
                    dynamic_friction=1.0,
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.4, 0.4)),
            )
        elif terrain_type == "trimesh":
            self.terrain = TerrainImporterCfg(
                prim_path="/World/ground",
                terrain_type="generator",
                terrain_generator=terrain.ROUGH_TERRAINS_CFG,
                max_init_terrain_level=10,
                collision_group=1,
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    friction_combine_mode="multiply",
                    restitution_combine_mode="multiply",
                    static_friction=1.0,
                    dynamic_friction=1.0,
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.4, 0.4)),
                debug_vis=False,
            )
        else:
            raise ValueError(f"Unknown terrain type: {terrain_type}")

        # robots
        self.robot: ArticulationCfg = dataclasses.MISSING

        self.light = AssetBaseCfg(
            prim_path="/World/light",
            spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
        )
        self.sky_light = AssetBaseCfg(
            prim_path="/World/skyLight",
            spawn=sim_utils.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0),
        )

        self.contact_forces = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*",
            history_length=int(config.get("contact_force_history_length", 3)),
            track_air_time=True,
            force_threshold=10.0,
            debug_vis=False,
        )


@configclass
class ModularTrackingEnvCfg(ManagerBasedRLEnvCfg):
    """Modular configuration for the tracking environment that uses Hydra composition."""

    def __init__(  # noqa: D417
        self,
        config,
        actions,
        observations,
        rewards,
        terminations,
        commands,
        events,
        curriculum,
        recorders,
        **kwargs,  # noqa: ARG002
    ):
        """Initialize the configuration with Hydra config.

        Args:
            hydra_cfg: Hydra configuration containing component specifications
        """
        super().__init__()
        self._setup_from_hydra(
            config,
            actions,
            observations,
            rewards,
            terminations,
            commands,
            events,
            curriculum,
            recorders,
        )
        self.override_settings()

    def _setup_from_hydra(
        self,
        config,
        actions,
        observations,
        rewards,
        terminations,
        commands,
        events,
        curriculum,
        recorders,
    ):
        """Setup configuration from Hydra config."""
        self.config = config
        # Scene settings
        self.scene = MySceneCfg(config=config)
        # Instantiate components using Hydra
        self.actions = common.custom_instantiate(actions, _recursive=True)
        self.observations = common.custom_instantiate(observations, _recursive=True)
        self.rewards = common.custom_instantiate(rewards, _recursive=True)
        self.terminations = common.custom_instantiate(terminations, _recursive=True)
        self.commands = common.custom_instantiate(commands, _recursive=True)
        self.events = common.custom_instantiate(events, _recursive=True)
        # Debug: Print instantiated events
        print(f"[DEBUG] Instantiated events: {self.events}")  # noqa: T201
        if hasattr(self.events, "__dict__"):
            for event_name, event_cfg in self.events.__dict__.items():
                if event_cfg is not None and not event_name.startswith("_"):
                    print(  # noqa: T201
                        f"[DEBUG]   Event '{event_name}': {type(event_cfg).__name__}"
                    )  # noqa: T201
        self.curriculum = common.custom_instantiate(curriculum, _recursive=True)
        self.recorders = common.custom_instantiate(recorders, _recursive=True)

    def override_settings(self):
        config = self.config
        # General settings
        self.decimation = config.get("decimation", 4)
        self.episode_length_s = config.get("episode_length_s", 10.0)

        # Simulation settings
        self.sim.dt = config.get("sim_dt", 0.005)
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**17

        # Increase collision stack size for scenes with complex collision meshes (e.g. staircases)
        gpu_collision_stack_size_exp = config.get("gpu_collision_stack_size_exp", 26)
        self.sim.physx.gpu_collision_stack_size = 2**gpu_collision_stack_size_exp

        # Increase PhysX GPU memory for scenes that add many collision objects.
        # Motion-conditioned terrain can create thousands of extra primitives across envs,
        # which mainly stresses the GPU broadphase aggregate-pair buffers.
        has_motion_terrain_scene = config.get("motion_terrain_enabled", False)
        if has_motion_terrain_scene:
            default_found_lost_pairs_exp = 24
            default_found_lost_aggregate_pairs_exp = 25 if has_motion_terrain_scene else 24
            default_total_aggregate_pairs_exp = 21
            found_lost_pairs_exp = config.get(
                "gpu_found_lost_pairs_capacity_exp", default_found_lost_pairs_exp
            )
            found_lost_aggregate_pairs_exp = config.get(
                "gpu_found_lost_aggregate_pairs_capacity_exp",
                default_found_lost_aggregate_pairs_exp,
            )
            total_aggregate_pairs_exp = config.get(
                "gpu_total_aggregate_pairs_capacity_exp", default_total_aggregate_pairs_exp
            )
            self.sim.physx.gpu_found_lost_pairs_capacity = config.get(
                "gpu_found_lost_pairs_capacity", 2**found_lost_pairs_exp
            )
            self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = config.get(
                "gpu_found_lost_aggregate_pairs_capacity", 2**found_lost_aggregate_pairs_exp
            )
            self.sim.physx.gpu_total_aggregate_pairs_capacity = config.get(
                "gpu_total_aggregate_pairs_capacity", 2**total_aggregate_pairs_exp
            )
            print(  # noqa: T201
                "[PhysX] GPU pair capacities: "
                f"found_lost={self.sim.physx.gpu_found_lost_pairs_capacity}, "
                f"found_lost_aggregate={self.sim.physx.gpu_found_lost_aggregate_pairs_capacity}, "
                f"total_aggregate={self.sim.physx.gpu_total_aggregate_pairs_capacity}"
            )

        # Viewer settings
        viewer_config = config.get("viewer", {})
        self.viewer = ViewerCfg(
            eye=viewer_config.get("eye", [4.5, 0.0, 4.0]),
            lookat=viewer_config.get("lookat", [0.0, 0.0, 0.0]),
        )

        robot_type = config["robot"].get("type", "g1")
        self.robot_mapping_resolver = None
        if robot_type == "g1":
            self.scene.robot = g1.G1_CYLINDER_MODEL_12_DEX_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
            self.actions.joint_pos.scale = g1.G1_MODEL_12_ACTION_SCALE
            self.isaaclab_to_mujoco_mapping = g1.G1_ISAACLAB_TO_MUJOCO_MAPPING
        elif robot_type == "l01":
            from giga_brain_wbc.envs.robots import l01

            self.scene.robot = l01.L01_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
            self.actions.joint_pos.scale = dict(l01.L01_ACTION_SCALE)
            # URDF import order is resolved from the actual articulation in the command.
            self.robot_mapping_resolver = l01.articulation_mapping
            self.isaaclab_to_mujoco_mapping = {}
        else:
            raise ValueError(f"Unsupported robot type: {robot_type}")
