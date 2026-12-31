"""MuJoCo simulation environment and loop for the Unitree G1 robot.

DefaultEnv owns the MuJoCo model/data, computes PD torques from Unitree SDK
commands, steps physics, and publishes observations back via the SDK bridge.
BaseSimulator wraps DefaultEnv with rate-limiting and viewer/image update loops.
"""

import pathlib
from pathlib import Path
import pickle
from threading import Event, Lock, Thread
import time
from typing import Dict
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation
from unitree_sdk2py.core.channel import ChannelFactoryInitialize

from deploy.unitree_g1.runtime.simulation.metric_utils import check_contact
from deploy.unitree_g1.runtime.camera.head_camera_tracking import HeadCameraTracker
from deploy.unitree_g1.runtime.simulation.sim_utils import get_subtree_body_names, reset_mujoco_data
from deploy.unitree_g1.runtime.simulation.terrain_loader import load_model_with_terrain
from deploy.unitree_g1.runtime.simulation.unitree_sdk2py_bridge import ElasticBand, UnitreeSdk2Bridge
from deploy.unitree_g1.runtime.simulation.robot import Robot

WBC_ROOT = Path(__file__).resolve().parents[4]


class DefaultEnv:
    """Base environment class that handles simulation environment setup and step"""

    def __init__(
        self,
        config: Dict[str, any],
        env_name: str = "default",
        camera_configs: Dict[str, any] = {},
        onscreen: bool = False,
        offscreen: bool = False,
        enable_image_publish: bool = False,
    ):
        self.config = config
        self.env_name = env_name
        self.robot = Robot(self.config)
        self.num_body_dof = self.robot.NUM_JOINTS
        self.num_hand_dof = self.robot.NUM_HAND_JOINTS
        self.sim_dt = self.config["SIMULATE_DT"]
        self.obs = None
        self.torques = np.zeros(self.num_body_dof + self.num_hand_dof * 2)
        self.torque_limit = np.array(self.robot.MOTOR_EFFORT_LIMIT_LIST)
        self.camera_configs = camera_configs

        if not camera_configs and offscreen and enable_image_publish:
            base_camera_config = {
                "height": int(self.config.get("CAMERA_HEIGHT", 720)),
                "width": int(self.config.get("CAMERA_WIDTH", 1280)),
                "mjcf_name": self.config.get("HEAD_CAMERA_NAME", "head_camera"),
            }
            if self.config.get("ENABLE_STEREO_CAMERA", True):
                eye_offset = abs(float(self.config.get("STEREO_EYE_OFFSET", 0.03)))
                self.camera_configs = {
                    "ego_view_left": {
                        **base_camera_config,
                        # MuJoCo camera local +X points to the robot's right for
                        # this mounting, so the left eye uses negative local X.
                        "eye_offset": -eye_offset,
                    },
                    "ego_view_right": {
                        **base_camera_config,
                        "eye_offset": eye_offset,
                    },
                }
            else:
                self.camera_configs = {
                    "ego_view": base_camera_config,
                }

        self.reward_lock = Lock()
        self.unitree_bridge = None
        self.onscreen = onscreen
        self.offscreen = offscreen
        self.enable_image_publish = enable_image_publish
        self.elastic_band = None
        # Thread-safe flags set by viewer key callback, consumed by sim_step (main thread)
        self._pending_reset = False
        self._pending_elastic_toggle_count = 0
        self._pending_perturbation_key = None
        self._camera_model_lock = Lock()

        self.init_scene()
        self.last_reward = 0

        # Image-publish rendering runs on its own thread so a slow X11/VNC or
        # GPU frame never stalls physics and LowState DDS publication.  Other
        # offscreen users retain the original synchronous API.
        self._async_render = self.offscreen and self.enable_image_publish
        self._render_thread = None
        self._render_stop_event = Event()
        self._render_request_event = Event()
        self._render_ready_event = Event()
        self._render_snapshot_lock = Lock()
        self._render_snapshot = None
        self._render_error = None
        self.renderers = {}
        if self.offscreen and not self._async_render:
            self.init_renderers()

        self.head_camera_tracker = None
        if self.config.get("ENABLE_HEAD_CAMERA_TRACKING", False):
            try:
                self.head_camera_tracker = HeadCameraTracker(
                    self.mj_model,
                    camera_name=self.config.get("HEAD_CAMERA_NAME", "head_camera"),
                    host=self.config.get("PICO_POSE_HOST", "localhost"),
                    port=int(self.config.get("PICO_POSE_PORT", 5556)),
                    smoothing_time=float(
                        self.config.get("HEAD_CAMERA_SMOOTHING_TIME", 0.03)
                    ),
                    stale_timeout=float(
                        self.config.get("HEAD_CAMERA_STALE_TIMEOUT", 1.0)
                    ),
                )
            except KeyError:
                print(
                    "Warning: PICO head-camera tracking requested, but MJCF camera "
                    f"{self.config.get('HEAD_CAMERA_NAME', 'head_camera')!r} was not found"
                )

        self.image_dt = self.config.get("IMAGE_DT", 0.033333)
        self.image_publish_process = None

    def start_image_publish_subprocess(self, start_method: str = "spawn", camera_port: int = 5555):
        from deploy.unitree_g1.runtime.camera.image_publish_utils import ImagePublishProcess

        if len(self.camera_configs) == 0:
            print(
                "Warning: No camera configs provided, image publishing subprocess will not be started"
            )
            return
        start_method = self.config.get("MP_START_METHOD", "spawn")
        self.image_publish_process = ImagePublishProcess(
            camera_configs=self.camera_configs,
            image_dt=self.image_dt,
            zmq_port=camera_port,
            start_method=start_method,
            verbose=self.config.get("verbose", False),
        )
        self.image_publish_process.start_process()

    def _get_dof_indices_by_class(self):
        root = ET.fromstring(self.mj_model_xml)

        joint_class_map = {}
        for joint_element in root.findall(".//joint[@class]"):
            joint_name = joint_element.get("name")
            joint_class = joint_element.get("class")
            if joint_name and joint_class:
                joint_id = mujoco.mj_name2id(
                    self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
                )
                if joint_id != -1:
                    dof_adr = self.mj_model.jnt_dofadr[joint_id]
                    if joint_class not in joint_class_map:
                        joint_class_map[joint_class] = []
                    joint_class_map[joint_class].append(dof_adr)
        return joint_class_map


    def init_scene(self):
        """Initialize the default robot scene"""
        xml_path = pathlib.Path(WBC_ROOT) / self.config["ROBOT_SCENE"]
        terrain_config_value = self.config.get("TERRAIN_CONFIG")
        terrain_config_path = None
        if terrain_config_value:
            terrain_config_path = pathlib.Path(terrain_config_value).expanduser()
            if not terrain_config_path.is_absolute():
                terrain_config_path = pathlib.Path(WBC_ROOT) / terrain_config_path

        self.mj_model, self.terrain_geom_names, self.mj_model_xml = load_model_with_terrain(
            xml_path,
            terrain_config_path,
        )

        # mujoco.Renderer rejects output dimensions larger than the model's
        # offscreen framebuffer (640x480 by default).  Match the framebuffer to
        # the largest configured camera so --camera-width/--camera-height work
        # without requiring a hard-coded <visual><global .../> in every MJCF.
        if self.camera_configs:
            required_width = max(
                int(camera_config["width"])
                for camera_config in self.camera_configs.values()
            )
            required_height = max(
                int(camera_config["height"])
                for camera_config in self.camera_configs.values()
            )
            self.mj_model.vis.global_.offwidth = max(
                int(self.mj_model.vis.global_.offwidth), required_width
            )
            self.mj_model.vis.global_.offheight = max(
                int(self.mj_model.vis.global_.offheight), required_height
            )

        self.mj_data = mujoco.MjData(self.mj_model)
        self.mj_model.opt.timestep = self.sim_dt
        self.torso_index = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.root_body = "pelvis"
        self.root_body_id = self.mj_model.body(self.root_body).id

        self.joint_class_map = self._get_dof_indices_by_class()

        self.perform_sysid_search = self.config.get("perform_sysid_search", False)

        # Check for static root link (fixed base)
        self.use_floating_root_link = "floating_base_joint" in [
            self.mj_model.joint(i).name for i in range(self.mj_model.njnt)
        ]
        self.use_constrained_root_link = "constrained_base_joint" in [
            self.mj_model.joint(i).name for i in range(self.mj_model.njnt)
        ]

        # MuJoCo qpos/qvel arrays start with root DOFs before joint DOFs:
        # floating base has 7 qpos (pos + quat) and 6 qvel (lin + ang velocity)
        if self.use_floating_root_link:
            self.qpos_offset = 7
            self.qvel_offset = 6
        else:
            if self.use_constrained_root_link:
                self.qpos_offset = 1
                self.qvel_offset = 1
            else:
                raise ValueError(
                    "No root link found --"
                    "The absolute static root will make the simulation unstable."
                )

        # Enable the elastic band
        if self.config["ENABLE_ELASTIC_BAND"] and self.use_floating_root_link:
            self.elastic_band = ElasticBand()
            self.band_attached_link = self.mj_model.body("pelvis").id

            if self.onscreen:
                self.viewer = mujoco.viewer.launch_passive(
                    self.mj_model,
                    self.mj_data,
                    key_callback=self._viewer_key_callback,
                    show_left_ui=False,
                    show_right_ui=False,
                )
            else:
                mujoco.mj_forward(self.mj_model, self.mj_data)
                self.viewer = None
        else:
            if self.onscreen:
                self.viewer = mujoco.viewer.launch_passive(
                    self.mj_model,
                    self.mj_data,
                    key_callback=self._viewer_key_callback,
                    show_left_ui=False,
                    show_right_ui=False,
                )
            else:
                mujoco.mj_forward(self.mj_model, self.mj_data)
                self.viewer = None

        if self.viewer:
            self.viewer.cam.azimuth = 120
            self.viewer.cam.elevation = -30
            self.viewer.cam.distance = 2.0
            self.viewer.cam.lookat = np.array([0, 0, 0.5])
            self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self.viewer.cam.trackbodyid = self.mj_model.body("pelvis").id

        self.body_joint_index = []
        self.left_hand_index = []
        self.right_hand_index = []
        for i in range(self.mj_model.njnt):
            name = self.mj_model.joint(i).name
            if any(
                [
                    part_name in name
                    for part_name in ["hip", "knee", "ankle", "waist", "shoulder", "elbow", "wrist"]
                ]
            ):
                self.body_joint_index.append(i)
            elif "left_hand" in name:
                self.left_hand_index.append(i)
            elif "right_hand" in name:
                self.right_hand_index.append(i)

        assert len(self.body_joint_index) == self.robot.NUM_JOINTS
        assert len(self.left_hand_index) == self.robot.NUM_HAND_JOINTS
        assert len(self.right_hand_index) == self.robot.NUM_HAND_JOINTS

        self.body_joint_index = np.array(self.body_joint_index)
        self.left_hand_index = np.array(self.left_hand_index)
        self.right_hand_index = np.array(self.right_hand_index)

    def init_renderers(self):
        self.renderers = {}
        for camera_name, camera_config in self.camera_configs.items():
            renderer = mujoco.Renderer(
                self.mj_model, height=camera_config["height"], width=camera_config["width"]
            )
            self.renderers[camera_name] = renderer

    def _render_camera(self, renderer, render_data, camera_name, camera_config):
        """Render one configured view, applying an optional local-X eye offset."""
        camera = camera_config.get("params", camera_config.get("mjcf_name", camera_name))
        camera_id = None
        original_world_position = None
        eye_offset = float(camera_config.get("eye_offset", 0.0))
        if eye_offset and "mjcf_name" in camera_config:
            camera_id = self.mj_model.camera(camera_config["mjcf_name"]).id
            original_world_position = render_data.cam_xpos[camera_id].copy()
            camera_matrix = render_data.cam_xmat[camera_id].reshape(3, 3)
            camera_right_world = camera_matrix[:, 0]
            render_data.cam_xpos[camera_id] = (
                original_world_position + eye_offset * camera_right_world
            )

        try:
            renderer.update_scene(render_data, camera=camera)
            return renderer.render()
        finally:
            if camera_id is not None:
                render_data.cam_xpos[camera_id] = original_world_position

    def start_async_renderer(self):
        """Start latest-only offscreen rendering without blocking simulation."""
        if not self._async_render or self._render_thread is not None:
            return

        self._render_thread = Thread(
            target=self._async_render_loop,
            name="mujoco-offscreen-render",
            daemon=True,
        )
        self._render_thread.start()
        if not self._render_ready_event.wait(timeout=15.0):
            raise RuntimeError("Timed out while initializing the MuJoCo offscreen renderer")
        if self._render_error is not None:
            raise RuntimeError(
                f"Failed to initialize the MuJoCo offscreen renderer: {self._render_error}"
            ) from self._render_error

    def stop_async_renderer(self):
        if self._render_thread is None:
            return
        self._render_stop_event.set()
        self._render_request_event.set()
        self._render_thread.join(timeout=5.0)
        if self._render_thread.is_alive():
            print("Warning: MuJoCo offscreen renderer did not stop within 5s")
        self._render_thread = None

    def _async_render_loop(self):
        """Render the newest submitted state; intermediate states are dropped."""
        render_data = None
        try:
            # OpenGL contexts are thread-affine, so renderer construction,
            # rendering, and close all happen inside this worker.
            self.init_renderers()
            render_data = mujoco.MjData(self.mj_model)
            self._render_ready_event.set()

            while not self._render_stop_event.is_set():
                if not self._render_request_event.wait(timeout=0.1):
                    continue
                self._render_request_event.clear()
                if self._render_stop_event.is_set():
                    break

                with self._render_snapshot_lock:
                    snapshot = self._render_snapshot
                if snapshot is None:
                    continue

                render_data.qpos[:] = snapshot["qpos"]
                render_data.mocap_pos[:] = snapshot["mocap_pos"]
                render_data.mocap_quat[:] = snapshot["mocap_quat"]
                render_data.time = snapshot["time"]

                render_caches = {}
                # Keep both eyes on one head orientation while temporarily
                # shifting the shared MuJoCo camera position.
                with self._camera_model_lock:
                    # HeadCameraTracker updates model.cam_quat. Refresh derived
                    # cam_xpos/cam_xmat once, then use that same pose for both eyes.
                    mujoco.mj_forward(self.mj_model, render_data)
                    for camera_name, camera_config in self.camera_configs.items():
                        renderer = self.renderers[camera_name]
                        render_caches[camera_name + "_image"] = self._render_camera(
                            renderer,
                            render_data,
                            camera_name,
                            camera_config,
                        )

                if self.image_publish_process is not None:
                    self.image_publish_process.update_shared_memory(render_caches)
        except Exception as exc:
            self._render_error = exc
            self._render_ready_event.set()
            print(f"Error in MuJoCo offscreen renderer: {exc}")
        finally:
            for renderer in self.renderers.values():
                try:
                    renderer.close()
                except Exception:
                    pass
            self.renderers = {}

    def compute_body_torques(self) -> np.ndarray:
        # PD control: tau = tau_ff + kp * (q_des - q) + kd * (dq_des - dq)
        body_torques = np.zeros(self.num_body_dof)
        if self.unitree_bridge is not None and self.unitree_bridge.low_cmd:
            for i in range(self.unitree_bridge.num_body_motor):
                if self.unitree_bridge.use_sensor:
                    body_torques[i] = (
                        self.unitree_bridge.low_cmd.motor_cmd[i].tau
                        + self.unitree_bridge.low_cmd.motor_cmd[i].kp
                        * (self.unitree_bridge.low_cmd.motor_cmd[i].q - self.mj_data.sensordata[i])
                        + self.unitree_bridge.low_cmd.motor_cmd[i].kd
                        * (
                            self.unitree_bridge.low_cmd.motor_cmd[i].dq
                            - self.mj_data.sensordata[i + self.unitree_bridge.num_body_motor]
                        )
                    )
                else:
                    body_torques[i] = (
                        self.unitree_bridge.low_cmd.motor_cmd[i].tau
                        + self.unitree_bridge.low_cmd.motor_cmd[i].kp
                        * (
                            self.unitree_bridge.low_cmd.motor_cmd[i].q
                            - self.mj_data.qpos[self.body_joint_index[i] + self.qpos_offset - 1]
                        )
                        + self.unitree_bridge.low_cmd.motor_cmd[i].kd
                        * (
                            self.unitree_bridge.low_cmd.motor_cmd[i].dq
                            - self.mj_data.qvel[self.body_joint_index[i] + self.qvel_offset - 1]
                        )
                    )
        return body_torques

    def get_head_pose(self) -> np.ndarray:
        root_pos = self.mj_data.body("torso_link").xpos.copy()
        # Reorder quaternion from MuJoCo [w,x,y,z] to scipy [x,y,z,w]
        root_quat = self.mj_data.body("torso_link").xquat.copy()[[1, 2, 3, 0]]
        head_pos = root_pos + Rotation.from_quat(root_quat).apply(np.array([0.0, 0.0, -0.044]))
        return np.concatenate((head_pos, root_quat))


    def compute_hand_torques(self) -> np.ndarray:
        left_hand_torques = np.zeros(self.num_hand_dof)
        right_hand_torques = np.zeros(self.num_hand_dof)
        if self.unitree_bridge is not None and self.unitree_bridge.low_cmd:
            for i in range(self.unitree_bridge.num_hand_motor):
                left_hand_torques[i] = (
                    self.unitree_bridge.left_hand_cmd.motor_cmd[i].tau
                    + self.unitree_bridge.left_hand_cmd.motor_cmd[i].kp
                    * (
                        self.unitree_bridge.left_hand_cmd.motor_cmd[i].q
                        - self.mj_data.qpos[self.left_hand_index[i] + self.qpos_offset - 1]
                    )
                    + self.unitree_bridge.left_hand_cmd.motor_cmd[i].kd
                    * (
                        self.unitree_bridge.left_hand_cmd.motor_cmd[i].dq
                        - self.mj_data.qvel[self.left_hand_index[i] + self.qvel_offset - 1]
                    )
                )
                right_hand_torques[i] = (
                    self.unitree_bridge.right_hand_cmd.motor_cmd[i].tau
                    + self.unitree_bridge.right_hand_cmd.motor_cmd[i].kp
                    * (
                        self.unitree_bridge.right_hand_cmd.motor_cmd[i].q
                        - self.mj_data.qpos[self.right_hand_index[i] + self.qpos_offset - 1]
                    )
                    + self.unitree_bridge.right_hand_cmd.motor_cmd[i].kd
                    * (
                        self.unitree_bridge.right_hand_cmd.motor_cmd[i].dq
                        - self.mj_data.qvel[self.right_hand_index[i] + self.qvel_offset - 1]
                    )
                )
        return np.concatenate((left_hand_torques, right_hand_torques))



    def prepare_obs(self) -> Dict[str, any]:
        obs = {}
        if self.use_floating_root_link:
            obs["floating_base_pose"] = self.mj_data.qpos[:7]
            obs["floating_base_vel"] = self.mj_data.qvel[:6]
            # Convert world-frame kinematic accel to body-frame specific force (IMU equivalent).
            # mj_data.qacc[:3] is kinematic (zero at rest), world-frame. A real IMU measures
            # specific force = kinematic_acc - gravity, in the body frame. We replicate that here
            # so the simulated IMU matches both the training data and the real G1 IMU.
            lin_acc_w = self.mj_data.qacc[:3].copy()           # world-frame kinematic linear accel
            gravity_w = self.mj_model.opt.gravity.copy()        # world-frame gravity [0, 0, -g]
            specific_force_w = lin_acc_w - gravity_w            # specific force in world frame
            root_quat_conj = np.array([self.mj_data.qpos[3], -self.mj_data.qpos[4],
                                        -self.mj_data.qpos[5], -self.mj_data.qpos[6]])
            specific_force_b = np.zeros(3)
            mujoco.mju_rotVecQuat(specific_force_b, specific_force_w, root_quat_conj)
            obs["floating_base_acc"] = np.concatenate([specific_force_b, self.mj_data.qacc[3:6]])
        else:
            obs["floating_base_pose"] = np.zeros(7)
            obs["floating_base_vel"] = np.zeros(6)
            obs["floating_base_acc"] = np.zeros(6)

        obs["secondary_imu_quat"] = self.mj_data.xquat[self.torso_index]

        pose = np.zeros(13)
        torso_link = self.mj_model.body("torso_link").id
        # mj_objectVelocity returns [ang_vel, lin_vel]; swap to [lin_vel, ang_vel]
        mujoco.mj_objectVelocity(
            self.mj_model, self.mj_data, mujoco.mjtObj.mjOBJ_BODY, torso_link, pose[7:13], 1
        )
        pose[7:10], pose[10:13] = (
            pose[10:13],
            pose[7:10].copy(),
        )
        obs["secondary_imu_vel"] = pose[7:13]

        obs["body_q"] = self.mj_data.qpos[self.body_joint_index + 7 - 1]
        obs["body_dq"] = self.mj_data.qvel[self.body_joint_index + 6 - 1]
        obs["body_ddq"] = self.mj_data.qacc[self.body_joint_index + 6 - 1]
        obs["body_tau_est"] = self.mj_data.actuator_force[self.body_joint_index - 1]
        if self.num_hand_dof > 0:
            obs["left_hand_q"] = self.mj_data.qpos[self.left_hand_index + self.qpos_offset - 1]
            obs["left_hand_dq"] = self.mj_data.qvel[self.left_hand_index + self.qvel_offset - 1]
            obs["left_hand_ddq"] = self.mj_data.qacc[self.left_hand_index + self.qvel_offset - 1]
            obs["left_hand_tau_est"] = self.mj_data.actuator_force[self.left_hand_index - 1]
            obs["right_hand_q"] = self.mj_data.qpos[self.right_hand_index + self.qpos_offset - 1]
            obs["right_hand_dq"] = self.mj_data.qvel[self.right_hand_index + self.qvel_offset - 1]
            obs["right_hand_ddq"] = self.mj_data.qacc[self.right_hand_index + self.qvel_offset - 1]
            obs["right_hand_tau_est"] = self.mj_data.actuator_force[self.right_hand_index - 1]
        obs["time"] = self.mj_data.time
        return obs

    def sim_step(self):
        # --- Process pending actions from keyboard (thread-safe: only flags are set in callback) ---
        if self._pending_reset:
            self._pending_reset = False
            self.reset()
            print("MuJoCo reset triggered.")

        if self._pending_elastic_toggle_count:
            toggle_count = self._pending_elastic_toggle_count
            self._pending_elastic_toggle_count = 0
            if self.elastic_band is None:
                print("MuJoCo elastic-band toggle ignored: elastic band is disabled in config.")
            elif toggle_count % 2:
                self.elastic_band.handle_keyboard_button("9")

        if self._pending_perturbation_key is not None:
            key = self._pending_perturbation_key
            self._pending_perturbation_key = None
            perturbation_x_body = 0.0
            perturbation_y_body = 0.0
            if key == "up":
                perturbation_x_body = 1.0
            elif key == "down":
                perturbation_x_body = -1.0
            elif key == "left":
                perturbation_y_body = 1.0
            elif key == "right":
                perturbation_y_body = -1.0

            vel_body = np.array([perturbation_x_body, perturbation_y_body, 0.0])
            vel_world = np.zeros(3)
            base_quat = self.mj_data.qpos[3:7]
            mujoco.mju_rotVecQuat(vel_world, vel_body, base_quat)
            self.mj_data.qvel[0] += vel_world[0]
            self.mj_data.qvel[1] += vel_world[1]
            mujoco.mj_forward(self.mj_model, self.mj_data)
            print(f"Perturbation applied: {key}")
        # --------------------------------------------------------------------------------

        self.obs = self.prepare_obs()
        self.unitree_bridge.PublishLowState(self.obs)
        if self.unitree_bridge.joystick:
            self.unitree_bridge.PublishWirelessController()
        if self.elastic_band:
            if self.elastic_band.enable and self.use_floating_root_link:
                pose = np.concatenate(
                    [
                        self.mj_data.xpos[self.band_attached_link],
                        self.mj_data.xquat[self.band_attached_link],
                        np.zeros(6),
                    ]
                )
                mujoco.mj_objectVelocity(
                    self.mj_model,
                    self.mj_data,
                    mujoco.mjtObj.mjOBJ_BODY,
                    self.band_attached_link,
                    pose[7:13],
                    0,
                )
                pose[7:10], pose[10:13] = pose[10:13], pose[7:10].copy()
                self.mj_data.xfrc_applied[self.band_attached_link] = self.elastic_band.Advance(pose)
            else:
                self.mj_data.xfrc_applied[self.band_attached_link] = np.zeros(6)
        body_torques = self.compute_body_torques()
        hand_torques = self.compute_hand_torques()
        # -1: actuator array is 0-based while joint indices from the model are 1-based
        self.torques[self.body_joint_index - 1] = body_torques
        if self.num_hand_dof > 0:
            self.torques[self.left_hand_index - 1] = hand_torques[: self.num_hand_dof]
            self.torques[self.right_hand_index - 1] = hand_torques[self.num_hand_dof :]

        self.torques = np.clip(self.torques, -self.torque_limit, self.torque_limit)

        if self.config["FREE_BASE"]:
            # Prepend 6 zeros for the floating-base root DOF actuators
            self.mj_data.ctrl = np.concatenate((np.zeros(6), self.torques))
        else:
            self.mj_data.ctrl = self.torques
        mujoco.mj_step(self.mj_model, self.mj_data)

        # Temporarily disabled: auto-reset on fall.
        # Use Backspace key to manually reset instead.
        # self.check_fall()

    # ---- Deprecated: apply_perturbation is now inlined in sim_step() for thread safety ----
    # Kept as a reference; perturbation logic has been moved to sim_step().

    def update_viewer(self):
        if self.viewer is not None:
            self.viewer.sync()

    def update_viewer_camera(self):
        if self.viewer is not None:
            if self.viewer.cam.type == mujoco.mjtCamera.mjCAMERA_TRACKING:
                self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            else:
                self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING

    def update_reward(self):
        with self.reward_lock:
            self.last_reward = 0


    def set_unitree_bridge(self, unitree_bridge):
        self.unitree_bridge = unitree_bridge

    def get_privileged_obs(self):
        return {}

    def update_render_caches(self):
        if self.head_camera_tracker is not None:
            with self._camera_model_lock:
                self.head_camera_tracker.update()
            reset_requested, elastic_toggle_count = (
                self.head_camera_tracker.consume_sim_commands()
            )
            if reset_requested:
                self._pending_reset = True
                print("PICO requested MuJoCo reset (right-stick double click).")
            if elastic_toggle_count:
                self._pending_elastic_toggle_count += elastic_toggle_count
                print(
                    "PICO requested MuJoCo elastic-band toggle "
                    "(right-stick single click)."
                )

        if self._async_render:
            # Copy only pose state needed by mj_forward/render.  Replacing the
            # snapshot makes this a bounded, latest-only queue.
            snapshot = {
                "qpos": self.mj_data.qpos.copy(),
                "mocap_pos": self.mj_data.mocap_pos.copy(),
                "mocap_quat": self.mj_data.mocap_quat.copy(),
                "time": self.mj_data.time,
            }
            with self._render_snapshot_lock:
                self._render_snapshot = snapshot
            self._render_request_event.set()
            return {}

        render_caches = {}
        with self._camera_model_lock:
            # Apply the newest tracked camera orientation to derived camera
            # world transforms before offsetting the two eye positions.
            mujoco.mj_forward(self.mj_model, self.mj_data)
            for camera_name, camera_config in self.camera_configs.items():
                renderer = self.renderers[camera_name]
                render_caches[camera_name + "_image"] = self._render_camera(
                    renderer,
                    self.mj_data,
                    camera_name,
                    camera_config,
                )

        if self.image_publish_process is not None:
            self.image_publish_process.update_shared_memory(render_caches)

        return render_caches

    def _viewer_key_callback(self, keycode: int):
        """Unified GLFW key callback for the MuJoCo viewer (runs in rendering thread).

        IMPORTANT: This callback runs in the GLFW rendering thread.
        To avoid race conditions with the main simulation thread, it must NOT
        directly mutate mj_data or call MuJoCo API functions. Instead it sets
        flags that are consumed by sim_step() in the main thread.
        """
        import glfw

        # Map GLFW key codes to string names
        key_map = {
            glfw.KEY_BACKSPACE: "backspace",
            glfw.KEY_UP: "up",
            glfw.KEY_DOWN: "down",
            glfw.KEY_LEFT: "left",
            glfw.KEY_RIGHT: "right",
            glfw.KEY_V: "v",
            glfw.KEY_7: "7",
            glfw.KEY_8: "8",
            glfw.KEY_9: "9",
        }
        key_str = key_map.get(keycode, None)
        if key_str is not None:
            self.handle_keyboard_button(key_str)

    def handle_keyboard_button(self, key):
        """Handle keyboard input (called from viewer key callback, rendering thread).

        Thread-safety: only sets flags or modifies simple Python attributes.
        MuJoCo API calls are deferred to sim_step() in the main thread.
        """
        # Reset: set flag, action performed in sim_step()
        if key == "backspace":
            self._pending_reset = True
        # Elastic band toggle: also deferred to sim_step().
        if key == "9":
            self._pending_elastic_toggle_count += 1
        # Camera toggle (safe: simple enum switch)
        if key == "v":
            self.update_viewer_camera()
        # Perturbation: set flag, action performed in sim_step()
        if key in ["up", "down", "left", "right"]:
            self._pending_perturbation_key = key



    def reset(self):
        reset_mujoco_data(self.mj_model, self.mj_data)


class BaseSimulator:
    """Base simulator class that handles initialization and running of simulations"""

    def __init__(
        self, config: Dict[str, any], env_name: str = "default", redis_client=None, **kwargs
    ):
        self.config = config
        self.env_name = env_name
        self.redis_client = redis_client
        if self.redis_client is not None:
            self.redis_client.set("push_left_hand", "false")
            self.redis_client.set("push_right_hand", "false")
            self.redis_client.set("push_torso", "false")

        # Create rate objects
        self.sim_dt = self.config["SIMULATE_DT"]
        self.reward_dt = self.config.get("REWARD_DT", 0.02)
        self.image_dt = self.config.get("IMAGE_DT", 0.033333)
        self.viewer_dt = self.config.get("VIEWER_DT", 0.02)
        self._running = True

        self.robot = Robot(self.config)
        self.sim_env = None

        # Create the environment
        if env_name == "default":
            self.sim_env = DefaultEnv(config, env_name, **kwargs)
        else:
            raise ValueError(
                f"Invalid environment name: {env_name}. "
                f"Only 'default' is supported in this minimal build."
            )

        try:
            if self.config.get("INTERFACE", None):
                ChannelFactoryInitialize(self.config["DOMAIN_ID"], self.config["INTERFACE"])
            else:
                ChannelFactoryInitialize(self.config["DOMAIN_ID"])
        except Exception as e:
            print(f"Note: Channel factory initialization attempt: {e}")

        self.init_unitree_bridge()
        self.sim_env.set_unitree_bridge(self.unitree_bridge)

        self.init_subscriber()
        self.init_publisher()

        self.sim_thread = None

    def start_as_thread(self):
        self.sim_thread = Thread(target=self.start)
        self.sim_thread.start()

    def start_image_publish_subprocess(self, start_method: str = "spawn", camera_port: int = 5555):
        self.sim_env.start_image_publish_subprocess(start_method, camera_port)

    def init_subscriber(self):
        pass

    def init_publisher(self):
        pass

    def init_unitree_bridge(self):
        self.unitree_bridge = UnitreeSdk2Bridge(self.config)
        if self.config["USE_JOYSTICK"]:
            self.unitree_bridge.SetupJoystick(
                device_id=self.config["JOYSTICK_DEVICE"], js_type=self.config["JOYSTICK_TYPE"]
            )

    def start(self):
        """Main simulation loop"""
        sim_cnt = 0
        ts = time.time()

        try:
            self.sim_env.start_async_renderer()
            while self._running and (
                (self.sim_env.viewer and self.sim_env.viewer.is_running())
                or (self.sim_env.viewer is None)
            ):
                step_start = time.monotonic()

                self.sim_env.sim_step()
                now = time.time()
                if now - ts > 1 / 10.0 and self.redis_client is not None:
                    head_pose = self.sim_env.get_head_pose()
                    self.redis_client.set("head_pos", pickle.dumps(head_pose[:3]))
                    self.redis_client.set("head_quat", pickle.dumps(head_pose[3:]))
                    ts = now

                if sim_cnt % int(self.viewer_dt / self.sim_dt) == 0:
                    self.sim_env.update_viewer()

                if sim_cnt % int(self.reward_dt / self.sim_dt) == 0:
                    self.sim_env.update_reward()

                if sim_cnt % int(self.image_dt / self.sim_dt) == 0:
                    self.sim_env.update_render_caches()

                # Simple rate limiter (replaces ROS rate)
                elapsed = time.monotonic() - step_start
                sleep_time = self.sim_dt - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

                sim_cnt += 1
        except KeyboardInterrupt:
            print("Simulator interrupted by user.")
        finally:
            self.close()

    def __del__(self):
        self.close()

    def reset(self):
        self.sim_env.reset()

    def close(self):
        self._running = False
        try:
            if self.sim_env is not None:
                self.sim_env.stop_async_renderer()
                if self.sim_env.head_camera_tracker is not None:
                    self.sim_env.head_camera_tracker.close()
                    self.sim_env.head_camera_tracker = None
                if self.sim_env.image_publish_process is not None:
                    self.sim_env.image_publish_process.stop()
                if self.sim_env.viewer is not None:
                    self.sim_env.viewer.close()
        except Exception as e:
            print(f"Warning during close: {e}")

    def get_privileged_obs(self):
        return self.sim_env.get_privileged_obs()

    def handle_keyboard_button(self, key):
        self.sim_env.handle_keyboard_button(key)
