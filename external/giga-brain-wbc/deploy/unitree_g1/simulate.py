"""Entry point for running a MuJoCo simulation loop with the G1 robot model.

Parses a YAML-based WBC config via tyro CLI, instantiates the G1 robot model,
and launches the simulator (optionally with offscreen image publishing).
"""

import os
import sys
from pathlib import Path
from typing import Dict

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tyro

from deploy.unitree_g1.runtime.simulation.configs import SimLoopConfig

ArgsConfig = SimLoopConfig


class SimWrapper:
    def __init__(self, robot_model, env_name: str, config: Dict[str, any], **kwargs):
        # Import after main() has selected the GL backend.  MuJoCo reads
        # MUJOCO_GL while its rendering modules are imported.
        from deploy.unitree_g1.runtime.simulation.simulator_factory import SimulatorFactory

        self.robot_model = robot_model
        self.config = config

        # Create simulator using factory
        self.sim = SimulatorFactory.create_simulator(
            config=self.config,
            env_name=env_name,
            **kwargs,
        )


def main(config: ArgsConfig):
    if config.enable_offscreen and not config.enable_onscreen:
        # EGL renders directly on the Jetson GPU and does not depend on the VNC
        # X server.  Respect an explicit user override for unusual platforms.
        os.environ.setdefault("MUJOCO_GL", "egl")
        print(f"Headless offscreen rendering backend: {os.environ['MUJOCO_GL']}")
    elif config.enable_offscreen and config.enable_onscreen:
        print(
            "Warning: onscreen + offscreen rendering shares the simulation loop. "
            "Under VNC this can starve LowState publishing; use "
            "--no-enable-onscreen for PICO-only rendering."
        )

    # These imports eventually load MuJoCo, so they must stay below the EGL
    # selection above.
    from deploy.unitree_g1.runtime.robot.g1 import instantiate_g1_robot_model
    from deploy.unitree_g1.runtime.simulation.simulator_factory import SimulatorFactory

    wbc_config = config.load_wbc_yaml()
    # NOTE: we will override the interface to local if it is not specified
    wbc_config["ENV_NAME"] = config.env_name
    wbc_config["CAMERA_WIDTH"] = config.camera_width
    wbc_config["CAMERA_HEIGHT"] = config.camera_height
    wbc_config["ENABLE_STEREO_CAMERA"] = config.enable_stereo_camera
    wbc_config["STEREO_EYE_OFFSET"] = config.stereo_eye_offset
    wbc_config["ENABLE_HEAD_CAMERA_TRACKING"] = config.enable_head_camera_tracking
    wbc_config["PICO_POSE_HOST"] = config.pico_pose_host
    wbc_config["PICO_POSE_PORT"] = config.pico_pose_port
    wbc_config["HEAD_CAMERA_NAME"] = config.head_camera_name
    wbc_config["HEAD_CAMERA_SMOOTHING_TIME"] = config.head_camera_smoothing_time
    wbc_config["HEAD_CAMERA_STALE_TIMEOUT"] = config.head_camera_stale_timeout

    if config.enable_image_publish:
        assert config.enable_offscreen, "enable_offscreen must be True when enable_image_publish is True"

    robot_model = instantiate_g1_robot_model()

    sim_wrapper = SimWrapper(
        robot_model=robot_model,
        env_name=config.env_name,
        config=wbc_config,
        onscreen=wbc_config.get("ENABLE_ONSCREEN", True),
        offscreen=wbc_config.get("ENABLE_OFFSCREEN", False),
        enable_image_publish=config.enable_image_publish,
    )
    # Start simulator as independent process
    SimulatorFactory.start_simulator(
        sim_wrapper.sim,
        as_thread=False,
        enable_image_publish=config.enable_image_publish,
        mp_start_method=config.mp_start_method,
        camera_port=config.camera_port,
    )


if __name__ == "__main__":
    config = tyro.cli(ArgsConfig)
    main(config)
