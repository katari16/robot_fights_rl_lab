from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    package_share = get_package_share_path("maker_l01_controller")
    config = package_share / "config" / "state_machine.yaml"
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "topic_prefix",
                choices=["simulation/", "hardware/"],
                description="ROS topic prefix of the running Maker backend.",
            ),
            Node(
                package="maker_l01_controller",
                executable="control_node",
                name="control_node",
                output="screen",
                emulate_tty=True,
                parameters=[
                    {"/topic_prefix": LaunchConfiguration("topic_prefix")},
                    {"/state_machine_config": str(config)},
                ],
            ),
        ]
    )
