"""Assemble the L01 ROS platform, runtime, state machine and Mods."""

from maker_l01_controller.framework.platform.cpu_affinity import (
    bootstrap_process_scheduling,
    CpuAffinityPlan,
)

_CPU_AFFINITY_PLAN = bootstrap_process_scheduling()

from pathlib import Path
from threading import Event

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from maker_l01_controller.framework.platform import RobotControlRuntime
from maker_l01_controller.framework.runtime.state_machine import load_state_machine_config
from maker_l01_controller.platform_io import COMMAND_DEFAULTS, PlatformIO


class ControlNode(Node):
    """Small composition root; maker-specific ROS details live in PlatformIO."""

    def __init__(self, *, cpu_affinity_plan: CpuAffinityPlan):
        super().__init__("control_node")
        self._shutting_down = Event()
        package_share = Path(get_package_share_directory("maker_l01_controller"))

        self.declare_parameter("/topic_prefix", "")
        topic_prefix = self.get_parameter("/topic_prefix").value
        if topic_prefix not in ("simulation/", "hardware/"):
            raise ValueError(
                "/topic_prefix must be either 'simulation/' or 'hardware/'"
            )
        self.declare_parameter(
            "/state_machine_config",
            str(package_share / "config" / "state_machine.yaml"),
        )
        config = load_state_machine_config(
            str(self.get_parameter("/state_machine_config").value)
        )
        self.declare_parameter("/state_machine_info_topic", "")
        self.declare_parameter("/state_machine_info_hz", 10.0)

        self.platform = PlatformIO(
            self,
            topic_prefix=topic_prefix,
            state_info_topic=str(
                self.get_parameter("/state_machine_info_topic").value
            ),
            shutdown_event=self._shutting_down,
        )
        self.runtime = RobotControlRuntime(
            config,
            built_in_mod_root=package_share / "mods",
            command_defaults=COMMAND_DEFAULTS,
            ros_node=self,
            platform=self.platform,
            cpu_affinity_plan=cpu_affinity_plan,
            fatal_callback=self._on_control_fatal,
        )
        self.platform.bind_runtime(self.runtime)

        info_hz = float(self.get_parameter("/state_machine_info_hz").value)
        self.state_info_timer = None
        if info_hz > 0.0:
            self.state_info_timer = self.create_timer(
                1.0 / info_hz,
                self.platform.publish_state_info,
                callback_group=self.platform.status_callback_group,
            )

    def _on_control_fatal(self, _message: str) -> None:
        self._shutting_down.set()
        rclpy.try_shutdown()

    def destroy_node(self):
        self._shutting_down.set()
        runtime = getattr(self, "runtime", None)
        if runtime is not None:
            try:
                runtime.close()
            except Exception as exc:
                self.get_logger().warning(f"control runtime cleanup failed: {exc}")
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ControlNode(cpu_affinity_plan=_CPU_AFFINITY_PLAN)
    executor = MultiThreadedExecutor(num_threads=3)
    try:
        executor.add_node(node)
        node.runtime.start()
        executor.spin()
    finally:
        try:
            node.destroy_node()
        finally:
            executor.shutdown()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
