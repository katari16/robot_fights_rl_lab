"""ROS topic and service adapter for the maker L01 backend."""

from collections import deque
import json
from threading import Event, Lock

import communication.msg as communication_msg
import communication.srv as communication_srv
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import QoSProfile, qos_profile_sensor_data
import sensor_msgs.msg
from std_msgs.msg import String

from maker_l01_controller.framework.joints import (
    JointCommandDefaults,
    JointDefault,
    JointStateBuffer,
)
from maker_l01_controller.framework.mod_api import MotorFrame
from maker_l01_controller.framework.platform import NamedJointStateSource, RobotObservation

from rclpy.node import Node

from maker_l01_controller.framework.platform import RobotControlRuntime


ROBOT_FRAME_ID = "l01"
SIMULATION_FRAME_ID = "maker_l01"
PD_BRAKE_STATE = "com.maker.basic_actions/pd_brake"
NORMAL_STATE = "com.maker.basic_actions/normal"
SIMULATION_BASE_HEIGHT_M = 1.1

# Policies own 29 body joints. Explicit defaults complete commands for the
# head and optional hands exposed by a maker backend.
COMMAND_DEFAULTS = JointCommandDefaults(
    {
        "head_y_joint": JointDefault(position=0.0, kp=16.747, kd=1.066),
        "head_z_joint": JointDefault(position=0.0, kp=16.747, kd=1.066),
        **{
            f"{side}_{joint}_joint": JointDefault(position=0.0, kp=0.0, kd=0.0)
            for side in ("left", "right")
            for joint in (
                "thumb_metacarpal",
                "thumb_proximal",
                "thumb_distal",
                "index_proximal",
                "index_distal",
                "middle_proximal",
                "middle_distal",
                "ring_proximal",
                "ring_distal",
                "pinky_proximal",
                "pinky_distal",
            )
        },
    }
)


class PlatformIO:
    """Translate maker ROS messages to the runtime's platform contract."""

    def __init__(
        self,
        node: 'Node',
        *,
        topic_prefix: str,
        state_info_topic: str = "",
        shutdown_event: Event,
    ) -> None:
        self.node = node
        self.topic_prefix = topic_prefix
        self.frame_id = (
            SIMULATION_FRAME_ID if topic_prefix == "simulation/" else ROBOT_FRAME_ID
        )
        self._shutdown_event = shutdown_event
        self.runtime: 'RobotControlRuntime | None' = None
        self.step = 0
        self._second_reset_at = 0.0
        self._auto_normal_pending = False
        self._simulation_reset_future = None
        self._simulation_reset_complete = "simulation" not in topic_prefix

        self._lock = Lock()
        self._joint_source = NamedJointStateSource(dtype=np.float64)
        self._joint_received = False
        self._bad_joint_state_warned = False
        self._joint_snapshot: JointStateBuffer | None = None
        self._observation: RobotObservation | None = None
        self._quat_xyzw = np.zeros(4, dtype=np.float64)
        self._quat_wxyz = np.zeros(4, dtype=np.float64)
        self._omega = np.zeros(3, dtype=np.float64)
        self._linear_acceleration = np.zeros(3, dtype=np.float64)
        self._raw_cmd_vel = np.zeros(3, dtype=np.float32)
        self._pending_remote_events: deque[str] = deque()
        self._quat_xyzw_snapshot = np.zeros(4, dtype=np.float64)
        self._quat_wxyz_snapshot = np.zeros(4, dtype=np.float64)
        self._omega_snapshot = np.zeros(3, dtype=np.float64)
        self._linear_acceleration_snapshot = np.zeros(3, dtype=np.float64)
        self._cmd_snapshot = np.zeros(3, dtype=np.float32)

        self.io_callback_group = MutuallyExclusiveCallbackGroup()
        self.status_callback_group = MutuallyExclusiveCallbackGroup()
        qos = QoSProfile(
            depth=1,
            durability=qos_profile_sensor_data.durability,
            reliability=qos_profile_sensor_data.reliability,
        )
        self.actuator_command_pub = node.create_publisher(
            communication_msg.ActuatorCmds, topic_prefix + "actuators_cmds", qos
        )
        self.state_info_pub = node.create_publisher(
            String, state_info_topic or topic_prefix + "state_machine_info", 10
        )
        self.actuator_state_sub = node.create_subscription(
            communication_msg.ActuatorStates,
            topic_prefix + "actuator_states",
            self._on_actuator_state,
            qos,
            callback_group=self.io_callback_group,
        )
        self.imu_sub = node.create_subscription(
            sensor_msgs.msg.Imu,
            topic_prefix + "imu_data",
            self._on_imu,
            qos,
            callback_group=self.io_callback_group,
        )
        self.remote_sub = node.create_subscription(
            communication_msg.MotionCommands,
            "motion_commands",
            self._on_motion_command,
            qos,
            callback_group=self.io_callback_group,
        )
        self.robot_reset_client = node.create_client(
            communication_srv.RobotReset, topic_prefix + "robot_reset"
        )
        self.simulation_reset_client = (
            node.create_client(
                communication_srv.SimulationReset,
                topic_prefix + "sim_reset",
            )
            if not self._simulation_reset_complete
            else None
        )

    def bind_runtime(self, runtime: 'RobotControlRuntime') -> None:
        if self.runtime is not None:
            raise RuntimeError("L01 platform runtime is already bound")
        self.runtime = runtime

    def startup_step(self, now: float) -> bool:
        runtime = self._require_runtime()
        if not self._simulation_reset_complete:
            self._advance_simulation_reset()
            return False
        if self.step == 0:
            if self._request_robot_reset(1, False):
                self.node.get_logger().info("robot reset step 1 requested")
                self._second_reset_at = now + 1.0
                self.step = 1
                if "simulation" in self.topic_prefix:
                    runtime.request_state(
                        PD_BRAKE_STATE,
                        trigger="AutoPdbreak",
                        transition="first_frame_switch",
                    )
                    self._auto_normal_pending = True
            return False
        if self.step == 1:
            with self._lock:
                joint_received = self._joint_received
            if not joint_received:
                return False
            if self._auto_normal_pending:
                if (
                    now < self._second_reset_at
                    or not runtime.is_state_active(PD_BRAKE_STATE)
                ):
                    return True
                if not self._request_robot_reset(2, True):
                    return True
                self.node.get_logger().info("robot reset step 2 requested")
                self.step = 2
                runtime.request_state(
                    NORMAL_STATE,
                    trigger="AutoRelease",
                    transition="soft_switch",
                )
                self._auto_normal_pending = False
                return True
            if now < self._second_reset_at:
                return False
            if not self._request_robot_reset(2, True):
                return False
            self.node.get_logger().info("robot reset step 2 requested")
            self.step = 2
            return False
        with self._lock:
            joint_received = self._joint_received
        if not joint_received:
            return False
        return True

    def _advance_simulation_reset(self) -> None:
        client = self.simulation_reset_client
        if client is None:
            raise RuntimeError("simulation reset client is unavailable")

        future = self._simulation_reset_future
        if future is None:
            with self._lock:
                if not self._joint_received:
                    return
                joint_names = tuple(self._joint_source.view.layout.names)
            if not client.wait_for_service(timeout_sec=0.2):
                if self._shutdown_event.is_set() or not rclpy.ok():
                    return
                self.node.get_logger().info(
                    "simulation reset service not available; waiting"
                )
                return

            request = communication_srv.SimulationReset.Request()
            request.header.frame_id = self.frame_id
            request.base_pose.position.z = SIMULATION_BASE_HEIGHT_M
            request.base_pose.orientation.w = 1.0
            request.joint_state.name = list(joint_names)
            request.joint_state.position = [0.0] * len(joint_names)
            request.joint_state.velocity = [0.0] * len(joint_names)
            request.joint_state.effort = [0.0] * len(joint_names)
            self._simulation_reset_future = client.call_async(request)
            self.node.get_logger().info("simulation pose reset requested")
            return

        if not future.done():
            return
        try:
            response = future.result()
        except Exception as exc:
            raise RuntimeError("simulation pose reset failed") from exc
        if response is None or not response.is_success:
            raise RuntimeError("simulation pose reset was rejected")
        self._simulation_reset_complete = True
        self.node.get_logger().info("simulation pose reset completed")

    def snapshot_control_inputs(self):
        with self._lock:
            latest = self._joint_source.view
            if self._joint_snapshot is None:
                self._joint_snapshot = JointStateBuffer(latest.layout, dtype=np.float64)
                self._observation = RobotObservation(
                    joints=self._joint_snapshot.view,
                    quat_xyzw=self._quat_xyzw_snapshot,
                    quat_wxyz=self._quat_wxyz_snapshot,
                    omega=self._omega_snapshot,
                    raw_cmd_vel=self._cmd_snapshot,
                    linear_acceleration=self._linear_acceleration_snapshot,
                )
            self._joint_snapshot.update(
                latest.position,
                latest.velocity,
                timestamp_ns=latest.timestamp_ns,
            )
            np.copyto(self._quat_xyzw_snapshot, self._quat_xyzw)
            np.copyto(self._quat_wxyz_snapshot, self._quat_wxyz)
            np.copyto(self._omega_snapshot, self._omega)
            np.copyto(self._linear_acceleration_snapshot, self._linear_acceleration)
            np.copyto(self._cmd_snapshot, self._raw_cmd_vel)
            events = tuple(self._pending_remote_events)
            self._pending_remote_events.clear()
        assert self._observation is not None
        return self._observation, events

    def publish_motor_frame(self, frame: MotorFrame) -> None:
        message = communication_msg.ActuatorCmds()
        message.header.frame_id = self.frame_id
        message.header.stamp = self.node.get_clock().now().to_msg()
        message.actuators_name = frame.layout.names
        message.pos = frame.qpos.tolist()
        message.vel = frame.vel.tolist()
        message.torque = frame.torque.tolist()
        message.kp = frame.kp.tolist()
        message.kd = frame.kd.tolist()
        self.actuator_command_pub.publish(message)

    def publish_state_info(self) -> None:
        info = self._require_runtime().snapshot()
        if info is None:
            return
        now = self.node.get_clock().now().nanoseconds
        info.update(
            stamp={
                "sec": int(now // 1_000_000_000),
                "nanosec": int(now % 1_000_000_000),
            },
            step=int(self.step),
        )
        message = String()
        message.data = json.dumps(info, ensure_ascii=False, sort_keys=True)
        self.state_info_pub.publish(message)

    def _request_robot_reset(self, reset_step: int, release: bool) -> bool:
        request = communication_srv.RobotReset.Request()
        request.reset_step = reset_step
        request.release = release
        request.header.frame_id = self.frame_id
        while not self.robot_reset_client.wait_for_service(timeout_sec=0.2):
            if self._shutdown_event.is_set() or not rclpy.ok():
                return False
            self.node.get_logger().info("robot reset service not available; waiting")
        self.robot_reset_client.call_async(request)
        return True

    def _on_actuator_state(self, message) -> None:
        with self._lock:
            try:
                latest = self._joint_source.update(
                    message.name,
                    message.position,
                    message.velocity,
                    timestamp_ns=self.node.get_clock().now().nanoseconds,
                )
            except (TypeError, ValueError) as exc:
                if not self._bad_joint_state_warned:
                    self.node.get_logger().error(f"invalid named joint state: {exc}")
                    self._bad_joint_state_warned = True
                return
            if not self._joint_received:
                self.node.get_logger().info(
                    "L01 state layout initialized from message names: "
                    f"{latest.layout.dof_num} joints"
                )
            self._joint_received = True
            self._bad_joint_state_warned = False

    def _on_motion_command(self, message) -> None:
        events = self._require_runtime().extract_remote_events(
            message, sync_only=self.step < 2
        )
        with self._lock:
            self._raw_cmd_vel[:] = (
                message.vel_des.x,
                message.vel_des.y,
                message.yawdot_des,
            )
            self._pending_remote_events.extend(events)

    def _on_imu(self, message) -> None:
        quaternion = message.orientation
        angular_velocity = message.angular_velocity
        acceleration = message.linear_acceleration
        with self._lock:
            self._quat_xyzw[:] = (
                quaternion.x,
                quaternion.y,
                quaternion.z,
                quaternion.w,
            )
            self._quat_wxyz[:] = (
                quaternion.w,
                quaternion.x,
                quaternion.y,
                quaternion.z,
            )
            self._omega[:] = (
                angular_velocity.x,
                angular_velocity.y,
                angular_velocity.z,
            )
            self._linear_acceleration[:] = (
                acceleration.x,
                acceleration.y,
                acceleration.z,
            )

    def _require_runtime(self) -> 'RobotControlRuntime':
        if self.runtime is None:
            raise RuntimeError("L01 platform runtime is not bound")
        return self.runtime


__all__ = ["COMMAND_DEFAULTS", "PlatformIO", "ROBOT_FRAME_ID"]
