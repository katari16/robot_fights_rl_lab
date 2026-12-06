"""MuJoCo bridge and camera options for the G1 controller."""
from dataclasses import dataclass
from pathlib import Path
import yaml
from deploy.unitree_g1.runtime.simulation.network import resolve_interface

@dataclass
class SimLoopConfig:
    interface: str = "sim"
    """DDS network interface; sim resolves to loopback."""
    sim_frequency: int = 200
    enable_offscreen: bool = False
    enable_onscreen: bool = True
    env_name: str = "default"
    terrain_config: str | None = None
    """Optional static terrain JSON; defaults to the bundled terrain config."""

    def load_wbc_yaml(self) -> dict:
        directory = Path(__file__).resolve().parents[2] / "config"
        with (directory / "simulation.yaml").open() as stream:
            config = yaml.safe_load(stream)
        interface, env_type = resolve_interface(self.interface)
        config.update(
            INTERFACE=interface, ENV_TYPE=env_type, SIMULATOR="mujoco",
            SIMULATE_DT=1 / self.sim_frequency,
            ENABLE_OFFSCREEN=self.enable_offscreen,
            ENABLE_ONSCREEN=self.enable_onscreen,
            TERRAIN_CONFIG=self.terrain_config or str(directory / "terrain.json"),
            verbose=self.verbose,
        )
        return config

    mp_start_method: str = "spawn"
    """Multiprocessing start method"""

    enable_image_publish: bool = False
    """Enable image publishing in simulation"""

    camera_port: int = 5559
    """Simulation image port; 5559 avoids the real-camera server on 5555."""

    camera_width: int = 1280
    """Native MuJoCo ego-camera render width."""

    camera_height: int = 720
    """Native MuJoCo ego-camera render height."""

    enable_stereo_camera: bool = True
    """Render distinct left/right ego views for PICO."""

    stereo_eye_offset: float = 0.03
    """Left/right eye offset from the head-camera center in metres."""

    enable_head_camera_tracking: bool = True
    """Make the MuJoCo head camera follow the PICO head relative to the torso."""

    pico_pose_host: str = "localhost"
    """Host running deploy/unitree_g1/teleop.py (the G1 adapter)."""

    pico_pose_port: int = 5556
    """G1 adapter PUB port; not the raw PICO source port."""

    head_camera_name: str = "head_camera"
    """MJCF camera controlled by the PICO head pose."""

    head_camera_smoothing_time: float = 0.03
    """Head-camera orientation smoothing time constant in seconds (0 disables)."""

    head_camera_stale_timeout: float = 1.0
    """Seconds without PICO data before a warning is printed."""

    verbose: bool = False
    """Verbose output, override the base config verbose"""
