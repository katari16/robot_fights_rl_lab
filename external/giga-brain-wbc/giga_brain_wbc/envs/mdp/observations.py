"""Observation functions for the manager-based RL environment MDP."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_apply_inverse, quat_conjugate, quat_inv, quat_mul, subtract_frame_transforms
import torch

from giga_brain_wbc.utils import joints as joint_utils
from giga_brain_wbc.envs.mdp import commands
from giga_brain_wbc.geometry import torch_transform

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.utils import configclass

# Joint ordering constants (Mujoco order for compatibility)
G1_MUJOCO_ORDER = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

# Index mappings for 29 DOF
isaaclab_to_mujoco_dof = [joint_utils.G1_ISAACLab_ORDER.index(i) for i in G1_MUJOCO_ORDER]
mujoco_to_isaaclab = [G1_MUJOCO_ORDER.index(i) for i in joint_utils.G1_ISAACLab_ORDER]


@configclass
class PolicyCfg(ObsGroup):
    """Configured observation terms; declaration order defines concatenation."""
    base_ang_vel = None
    body_lin_acc = None
    joint_pos = None
    joint_vel = None
    actions = None
    gravity_dir = None


@configclass
class PrivilegedCfg(ObsGroup):
    """Configured observation terms; declaration order defines concatenation."""
    g1_anchor_command_multi_future = None
    g1_anchor_root_pos_dif_l_mf = None
    g1_anchor_root_rot_dif_l_mf = None
    body_pos = None
    body_ori = None
    base_lin_vel = None
    base_ang_vel = None
    joint_pos = None
    joint_vel = None
    actions = None
    gravity_dir = None


@configclass
class TokenizerCfg(ObsGroup):
    """Configured observation terms; declaration order defines concatenation."""
    masked_joint_pos_multi_future = None
    masked_root_rot_robot_multi_future = None
    masked_root_pos_ref_multi_future = None
    masked_root_pos_robot_multi_future = None
    tracking_ref_gravity_multi_future = None
    tracking_clean_target = None
    masked_mask_type = None


@configclass
class AuxCfg(ObsGroup):
    """Training-only auxiliary observations (never consumed by the policy net).

    These terms are collected per environment step and reach the auxiliary
    losses through the policy input dict, but they are *not* part of the
    ``policy``/``critic`` observation groups, so the actor input width, the
    444-d encoder input and the 157-d decoder input are unaffected.

    The group has two kinds of terms, both deliberately noise-free
    (``enable_corruption: false``):

    * noise-free copies of the next-state policy terms (``base_ang_vel``,
      ``body_lin_acc``, ``joint_pos``, ``joint_vel``, ``gravity_dir``). They use
      the *same functions and parameters* as the ``policy`` terms, so values are
      on exactly the same scale; only the additive corruption is missing. The
      ``s_pred`` loss uses them as its regression target, so the label is the
      true state instead of the noisy policy observation;
    * ``robot_root_pose_w``: world pose of the robot root for the appended
      root-pose delta target.
    """
    base_ang_vel = None
    body_lin_acc = None
    joint_pos = None
    joint_vel = None
    gravity_dir = None
    robot_root_pose_w = None


@configclass
class ObservationsCfg:
    """Observation groups for the supported G1 policy."""
    policy: PolicyCfg = None
    critic: PrivilegedCfg = None
    tokenizer: TokenizerCfg = None
    aux: AuxCfg = None


def command_max(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get maximum reference body positions in heading-local frame.

    Returns:
        torch.Tensor: Flattened body positions, shape (num_envs, num_bodies * 3).
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)

    return command.command_max


def command_vel(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get reference body velocities.

    Returns:
        torch.Tensor: Flattened body velocities, shape (num_envs, vel_dim).
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    return command.command_vel


def command_max_diff(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get difference between reference and robot body positions.

    Returns:
        torch.Tensor: Flattened position differences, shape (num_envs, num_bodies * 3).
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    return command.command_max_diff


def command_max_diff_multi_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get reference-minus-robot body position differences for multiple future frames.

    Returns:
        torch.Tensor: Flattened multi-future differences,
            shape (num_envs, num_future_frames * num_bodies * 3).
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    return command.command_max_diff_multi_future


def command_z(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get reference root z-height.

    Returns:
        torch.Tensor: Root z-height, shape (num_envs, 1).
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    return command.command_z


def command_z_multi_future(
    env: ManagerBasedEnv, command_name: str, non_flatten=False
) -> torch.Tensor:
    """Get reference root z-heights for multiple future frames.

    Args:
        command_name: Name of the tracking command term.
        non_flatten: If True, return shape (num_envs, num_future_frames, 1).

    Returns:
        torch.Tensor: Z-heights, shape (num_envs, num_future_frames) when flattened.
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    if non_flatten:
        return command.command_z_multi_future.reshape(
            command.num_envs, command.num_future_frames, -1
        )
    else:
        return command.command_z_multi_future


def command_max_multi_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get maximum reference body positions for multiple future frames in heading-local frame.

    Returns:
        torch.Tensor: Flattened multi-future body positions,
            shape (num_envs, num_future_frames * num_bodies * 3).
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    return command.command_max_multi_future


def command_multi_future(
    env: ManagerBasedEnv, command_name: str, non_flatten=False
) -> torch.Tensor:
    """Get reference body positions in body-local frame for multiple future frames.

    Args:
        command_name: Name of the tracking command term.
        non_flatten: If True, return shape (num_envs, num_future_frames, num_bodies * 3).

    Returns:
        torch.Tensor: Body positions, shape (num_envs, num_future_frames * num_bodies * 3)
            when flattened.
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    if non_flatten:
        return command.command_multi_future.reshape(command.num_envs, command.num_future_frames, -1)
    else:
        return command.command_multi_future


def command_multi_future_joint_pos(
    env: ManagerBasedEnv, command_name: str, non_flatten=False
) -> torch.Tensor:
    """Get reference joint positions for multiple future frames.

    Args:
        command_name: Name of the tracking command term.
        non_flatten: If True, return shape (num_envs, num_future_frames, num_joints).

    Returns:
        torch.Tensor: Joint positions, shape (num_envs, num_future_frames * num_joints)
            when flattened.
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    if non_flatten:
        return command.command_multi_future_joint_pos.reshape(
            command.num_envs, command.num_future_frames, -1
        )
    else:
        return command.command_multi_future_joint_pos


def command_multi_future_joint_body_pos(
    env: ManagerBasedEnv, command_name: str, non_flatten=False
) -> torch.Tensor:
    """Get reference joint body positions for multiple future frames.

    Args:
        command_name: Name of the tracking command term.
        non_flatten: If True, return shape (num_envs, num_future_frames, num_joints * 3).

    Returns:
        torch.Tensor: Joint body positions, shape (num_envs, num_future_frames * num_joints * 3)
            when flattened.
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    if non_flatten:
        return command.command_multi_future_joint_body_pos.reshape(
            command.num_envs, command.num_future_frames, -1
        )
    else:
        return command.command_multi_future_joint_body_pos


def command_multi_future_joint_body_diff_pos(
    env: ManagerBasedEnv, command_name: str, non_flatten=False
) -> torch.Tensor:
    """Get reference-minus-robot joint body position differences for multiple future frames.

    Args:
        command_name: Name of the tracking command term.
        non_flatten: If True, return shape (num_envs, num_future_frames, num_joints * 3).

    Returns:
        torch.Tensor: Joint body position differences,
            shape (num_envs, num_future_frames * num_joints * 3) when flattened.
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    if non_flatten:
        return command.command_multi_future_joint_body_diff_pos.reshape(
            command.num_envs, command.num_future_frames, -1
        )
    else:
        return command.command_multi_future_joint_body_diff_pos


def command_multi_future_joint_body_abs_pos(
    env: ManagerBasedEnv, command_name: str, non_flatten=False
) -> torch.Tensor:
    """Get absolute reference joint body positions for multiple future frames.

    Args:
        command_name: Name of the tracking command term.
        non_flatten: If True, return shape (num_envs, num_future_frames, num_joints * 3).

    Returns:
        torch.Tensor: Absolute joint body positions,
            shape (num_envs, num_future_frames * num_joints * 3) when flattened.
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    if non_flatten:
        return command.command_multi_future_joint_body_abs_pos.reshape(
            command.num_envs, command.num_future_frames, -1
        )
    else:
        return command.command_multi_future_joint_body_abs_pos


def command_multi_future_lower_body(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get reference lower-body positions for multiple future frames in body-local frame.

    Returns:
        torch.Tensor: Flattened lower-body positions,
            shape (num_envs, num_future_frames * lower_body_dim).
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    return command.command_multi_future_lower_body


def command_multi_future_lower_body_joint_pos(
    env: ManagerBasedEnv, command_name: str
) -> torch.Tensor:
    """Get reference lower-body joint positions for multiple future frames.

    Returns:
        torch.Tensor: Flattened lower-body joint positions,
            shape (num_envs, num_future_frames * lower_body_joints).
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    return command.command_multi_future_lower_body_joint_pos


def command_max_diff_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get reference-minus-robot body position differences in world frame.

    Returns:
        torch.Tensor: Flattened position differences, shape (num_envs, num_bodies * 3).
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    return command.command_max_diff_w


def command_max_diff_w_multi_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get reference-minus-robot body position differences in world frame for multiple future frames.

    Returns:
        torch.Tensor: Flattened multi-future differences,
            shape (num_envs, num_future_frames * num_bodies * 3).
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    return command.command_max_diff_w_multi_future


def command_max_diff_l(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get reference-minus-robot body position differences in body-local frame.

    Returns:
        torch.Tensor: Flattened position differences, shape (num_envs, num_bodies * 3).
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    return command.command_max_diff_l


def command_max_diff_l_multi_future(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get reference-minus-robot body position differences in body-local frame for multiple future frames.

    Returns:
        torch.Tensor: Flattened multi-future differences,
            shape (num_envs, num_future_frames * num_bodies * 3).
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    return command.command_max_diff_l_multi_future


def gravity_dir(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Compute gravity direction in the robot anchor (pelvis) frame.

    Transforms the world-frame down vector into the robot's local frame.
    Provides the policy with tilt/orientation information.

    Returns:
        torch.Tensor: Gravity direction vector, shape (num_envs, 3).
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    gravity_dir = quat_apply(quat_inv(command.robot_anchor_quat_w), command.down_dir)
    return gravity_dir


def robot_anchor_lin_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get robot anchor (pelvis) linear velocity in world frame.

    Returns:
        torch.Tensor: Linear velocity xyz, shape (num_envs, 3).
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, :3].view(env.num_envs, -1)


def body_lin_acc(env: ManagerBasedEnv, command_name: str = "motion") -> torch.Tensor:
    """Body linear acceleration in base frame, **with** gravity included.

    Computes the specific force (IMU accelerometer equivalent):
    1. Takes root-body linear acceleration in world frame from the physics engine
    2. Rotates it into the base frame
    3. Adds the gravity vector (also rotated into base frame)

    This matches what a real IMU's accelerometer would measure: at rest on flat
    ground the output is [0, 0, +g] (upward in base frame), because the IMU
    measures the reaction force that counters gravity.

    The real G1's ``imu_state().accelerometer()`` provides this same quantity
    directly — no gravity compensation is needed at deployment time.

    Returns:
        torch.Tensor: Linear acceleration xyz **with gravity**, shape (num_envs, 3).
    """  # noqa: D205
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    robot = command.robot

    # Root-body kinematic linear acceleration in WORLD frame (no gravity).
    # body_lin_acc_w shape: (num_envs, num_bodies, 3); body 0 = pelvis.
    lin_acc_w = robot.data.body_lin_acc_w[:, 0, :]

    # Rotate world-frame acceleration into base frame.
    # quat_apply_inverse(q, v) rotates v from world frame to body frame.
    root_quat_w = robot.data.root_quat_w
    lin_acc_b = quat_apply_inverse(root_quat_w, lin_acc_w)

    # projected_gravity_b is the gravity DIRECTION in the base frame (NOT upward).
    # Isaac Lab projects world gravity [0,0,-g] → base frame:
    #   upright robot → [0, 0, -1] (pointing DOWN).
    # Gravity vector in body frame = projected_gravity_b * g = [0, 0, -9.81].
    #
    # IMU accelerometer = specific force = kinematic_acc - gravity.
    # At rest: lin_acc_b=0, specific_force = 0 - [0,0,-9.81] = [0,0,+9.81] ✓
    # Which matches the real G1 IMU reading on flat ground.
    projected_gravity_b = robot.data.projected_gravity_b

    gravity_mag = env.scene.cfg.gravity[2] if hasattr(env.scene.cfg, "gravity") else 9.81
    if isinstance(gravity_mag, (list, tuple)):
        gravity_mag = abs(gravity_mag[2])
    gravity_mag = abs(float(gravity_mag))

    return (lin_acc_b - projected_gravity_b * gravity_mag).view(env.num_envs, -1)


def robot_root_pose_w(env: ManagerBasedEnv, command_name: str = "motion") -> torch.Tensor:
    """World pose of the robot articulation root (training-only auxiliary target).

    Returns ``[position(3) | quaternion wxyz(4)]`` of the robot root body. For
    the G1 the root body is the pelvis, so this matches the MuJoCo ``qpos[:7]``
    used by the evaluation harness and ``command.robot_anchor_{pos,quat}_w``.

    The term is only consumed by training-side auxiliary losses (e.g. the
    next-frame root-pose target of ``s_pred``); it is deliberately kept out of
    the ``policy``/``critic`` groups so the deployed observation contract does
    not change.

    Returns:
        torch.Tensor: Pose vector, shape ``(num_envs, 7)``.
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    robot = command.robot
    return torch.cat([robot.data.root_pos_w, robot.data.root_quat_w], dim=-1)


def robot_anchor_ang_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get robot anchor (pelvis) angular velocity in world frame.

    Returns:
        torch.Tensor: Angular velocity xyz, shape (num_envs, 3).
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, 3:6].view(env.num_envs, -1)


def robot_body_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get robot body positions in robot anchor (pelvis) local frame.

    Transforms all tracked body positions from world frame into the robot's
    anchor frame using subtract_frame_transforms.

    Returns:
        torch.Tensor: Flattened body positions, shape (num_envs, num_bodies * 3).
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    pos_b, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )

    return pos_b.view(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Get robot body orientations in robot anchor (pelvis) local frame as 6D rotation.

    Returns:
        torch.Tensor: First two columns of each body's rotation matrix,
            shape (num_envs, num_bodies * 6).
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    _, ori_b = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(mat.shape[0], -1)


def g1_anchor_command_multi_future(
    env: ManagerBasedEnv, command_name: str, non_flatten=False
) -> torch.Tensor:
    """Get g1_anchor reference joint positions and velocities for multiple future frames (50Hz).

    Uses g1_anchor-specific future frames (dt=0.02s) instead of the original
    G1 future frames (dt=0.1s).

    Args:
        command_name: Name of the tracking command term.
        non_flatten: If True, return shape (num_envs, g1_anchor_num_future_frames, num_dof*2).

    Returns:
        torch.Tensor: Joint pos+vel, shape (num_envs, g1_anchor_num_future_frames * num_dof * 2)
            when flattened.
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    data = torch.cat(
        [command.g1_anchor_joint_pos_multi_future, command.g1_anchor_joint_vel_multi_future],
        dim=-1,
    )
    if non_flatten:
        return data.reshape(command.num_envs, command.g1_anchor_num_future_frames, -1)
    return data


def g1_anchor_joint_pos_command_multi_future(
    env: ManagerBasedEnv, command_name: str, non_flatten=False
) -> torch.Tensor:
    """Get g1_anchor reference joint positions only (no velocities) for masked-reference encoder.

    Returns only the joint_pos half (290d) of the full g1_anchor_command_multi_future (580d).
    Used by the masked-reference encoder for position-only reference tracking.

    Args:
        command_name: Name of the tracking command term.
        non_flatten: If True, return shape (num_envs, g1_anchor_num_future_frames, num_dof).

    Returns:
        torch.Tensor: Joint positions, shape (num_envs, g1_anchor_num_future_frames * num_dof)
            when flattened.
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    data = command.g1_anchor_joint_pos_multi_future
    if non_flatten:
        return data.reshape(command.num_envs, command.g1_anchor_num_future_frames, -1)
    return data


def g1_anchor_root_rot_dif_l_mf(
    env: ManagerBasedEnv, command_name: str, non_flatten=False
) -> torch.Tensor:
    """Get g1_anchor root orientation difference for multiple future frames (50Hz).

    Computes reference root orientation relative to current simulated robot root,
    expressed as 6D rotation. Uses g1_anchor-specific frames (dt=0.02s).

    Args:
        command_name: Name of the tracking command term.
        non_flatten: If True, return shape (num_envs, g1_anchor_num_future_frames, 6).

    Returns:
        torch.Tensor: 6D rotation differences,
            shape (num_envs, g1_anchor_num_future_frames * 6) when flattened.
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    if non_flatten:
        return command.g1_anchor_root_rot_dif_l_multi_future.reshape(
            env.num_envs, command.g1_anchor_num_future_frames, -1
        )
    return command.g1_anchor_root_rot_dif_l_multi_future


def g1_anchor_root_pos_dif_l_mf(
    env: ManagerBasedEnv, command_name: str, non_flatten=False
) -> torch.Tensor:
    """Get g1_anchor root position difference for multiple future frames (50Hz).

    Computes reference root position relative to current simulated robot root,
    expressed in robot-local frame. Uses g1_anchor-specific frames (dt=0.02s).

    Args:
        command_name: Name of the tracking command term.
        non_flatten: If True, return shape (num_envs, g1_anchor_num_future_frames, 3).

    Returns:
        torch.Tensor: Position differences,
            shape (num_envs, g1_anchor_num_future_frames * 3) when flattened.
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    if non_flatten:
        return command.g1_anchor_root_pos_dif_l_multi_future.reshape(
            env.num_envs, command.g1_anchor_num_future_frames, -1
        )
    return command.g1_anchor_root_pos_dif_l_multi_future


def g1_anchor_root_pos_ref_dif_l_mf(
    env: ManagerBasedEnv, command_name: str, non_flatten=False
) -> torch.Tensor:
    """Get g1_anchor root position ref-diff for multiple future frames (50Hz).

    Computes reference root position at t→t+9 relative to reference root
    position at t-1, expressed in the t-1 reference root's local frame.
    Pure reference-internal difference, independent of robot state.

    Args:
        command_name: Name of the tracking command term.
        non_flatten: If True, return shape (num_envs, g1_anchor_num_future_frames, 3).

    Returns:
        torch.Tensor: Position ref-differences,
            shape (num_envs, g1_anchor_num_future_frames * 3) when flattened.
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    if non_flatten:
        return command.g1_anchor_root_pos_ref_dif_l_multi_future.reshape(
            env.num_envs, command.g1_anchor_num_future_frames, -1
        )
    return command.g1_anchor_root_pos_ref_dif_l_multi_future


def masked_joint_pos_multi_future(
    env: ManagerBasedEnv, command_name: str, non_flatten: bool = True
) -> torch.Tensor:
    """Masked 50 Hz reference joint positions (10 x 29 for G1)."""
    return g1_anchor_joint_pos_command_multi_future(env, command_name, non_flatten)


def masked_root_rot_robot_multi_future(
    env: ManagerBasedEnv, command_name: str, non_flatten: bool = True
) -> torch.Tensor:
    """Masked robot-to-reference root rotations in the existing 6D format."""
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    data = command.g1_anchor_root_rot_dif_l_multi_future
    if non_flatten:
        return data.reshape(env.num_envs, command.g1_anchor_num_future_frames, 6)
    return data


def masked_root_pos_ref_multi_future(
    env: ManagerBasedEnv, command_name: str, non_flatten: bool = True
) -> torch.Tensor:
    """Masked reference-future root positions relative to reference t-1."""
    return g1_anchor_root_pos_ref_dif_l_mf(env, command_name, non_flatten)


def masked_root_pos_robot_multi_future(
    env: ManagerBasedEnv, command_name: str, non_flatten: bool = True
) -> torch.Tensor:
    """Masked future reference-root positions relative to the current robot."""
    return g1_anchor_root_pos_dif_l_mf(env, command_name, non_flatten)


def tracking_ref_gravity_multi_future(
    env: ManagerBasedEnv, command_name: str, non_flatten: bool = True
) -> torch.Tensor:
    """Unit world-down vector expressed in each future reference root frame."""
    gravity = g1_anchor_gravity_dir_mf(env, command_name, non_flatten=True)
    gravity = torch.nn.functional.normalize(gravity, dim=-1)
    if non_flatten:
        return gravity
    return gravity.reshape(env.num_envs, -1)


def tracking_clean_target(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Clean, unmasked 440d Tracking kinematic reconstruction target.

    Canonical order is joint position (290), robot-relative root rotation
    (60), reference-relative root translation (30), robot-relative root
    translation (30), and reference projected gravity (30).
    """
    blocks = (
        masked_joint_pos_multi_future(env, command_name, non_flatten=False),
        masked_root_rot_robot_multi_future(env, command_name, non_flatten=False),
        masked_root_pos_ref_multi_future(env, command_name, non_flatten=False),
        masked_root_pos_robot_multi_future(env, command_name, non_flatten=False),
        tracking_ref_gravity_multi_future(env, command_name, non_flatten=False),
    )
    return torch.cat(blocks, dim=-1)


def masked_mask_type(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Return the current per-environment Masked mask type as shape (N, 1)."""
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    return command.masked_mask_type[:, None]


def g1_anchor_gravity_dir_mf(
    env: ManagerBasedEnv, command_name: str, non_flatten=False
) -> torch.Tensor:
    """Get gravity direction in reference anchor frame for g1_anchor future frames.

    Computes the world-frame down vector rotated into each future reference
    anchor body's local frame. Pure reference-internal information for the
    g1_anchor encoder.

    Args:
        command_name: Name of the tracking command term.
        non_flatten: If True, return shape ``(num_envs, g1_anchor_num_future_frames, 3)``.

    Returns:
        torch.Tensor: Gravity direction vectors,
            shape ``(num_envs, g1_anchor_num_future_frames * 3)`` when flattened.
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    if non_flatten:
        return command.g1_anchor_gravity_dir_multi_future.reshape(
            env.num_envs, command.g1_anchor_num_future_frames, -1
        )
    return command.g1_anchor_gravity_dir_multi_future


# =============================================================================
# Point5 Encoder Observations (replaces SMPL encoder)
# =============================================================================


# =============================================================================
# Egocentric joint transforms and root transforms relative to first frame
# =============================================================================


def heading_diff_robot_ref(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Relative heading from robot to reference motion's first target frame.

    Computes the rotation from the robot's heading to the reference motion's first
    future frame heading as a single-frame 6D rotation.

    Returns:
        torch.Tensor: 6D rotation matrix representation, shape (num_envs, 6)
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    return command.heading_diff_robot_ref


### 3 point force based tracking


# =============================================================================
# Body-only observation functions (for pre-trained action_transform_module)
# Uses get_body_joint_indices from joint_utils.py


def ref_root_pos_future_b(env, command_name: str, flatten: bool = False) -> torch.Tensor:
    """Get reference root positions for future frames in robot anchor frame.

    Args:
        command_name: Name of the tracking command term.
        flatten: If True, return shape (num_envs, num_future_frames * 3).

    Returns:
        torch.Tensor: Reference root positions,
            shape (num_envs, num_future_frames, 3) or flattened.
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    ref_root_pos_future_w = command.anchor_pos_w_multi_future.view(
        command.num_envs, command.num_future_frames, -1
    )
    robot_root_pos_w = command.robot_anchor_pos_w.unsqueeze(1)
    robot_root_quat_w = command.robot_anchor_quat_w.unsqueeze(1)
    robot_root_quat_w = robot_root_quat_w.expand(-1, command.num_future_frames, -1)

    ref_root_pos_future_b = quat_apply_inverse(
        robot_root_quat_w, ref_root_pos_future_w - robot_root_pos_w
    )
    if flatten:
        return ref_root_pos_future_b.reshape(command.num_envs, -1)
    return ref_root_pos_future_b.reshape(command.num_envs, command.num_future_frames, -1)


def ref_root_ori_future_b(env, command_name: str, flatten: bool = False) -> torch.Tensor:
    """Get reference root orientations for future frames in robot anchor frame as 6D rotation.

    Args:
        command_name: Name of the tracking command term.
        flatten: If True, return shape (num_envs, num_future_frames * 6).

    Returns:
        torch.Tensor: 6D rotation representations,
            shape (num_envs, num_future_frames, 6) or flattened.
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    ref_root_quat_future_w = command.anchor_quat_w_multi_future.view(
        command.num_envs, command.num_future_frames, -1
    )
    robot_root_quat_w = command.robot_anchor_quat_w.unsqueeze(1)
    robot_root_quat_w = robot_root_quat_w.expand(-1, command.num_future_frames, -1)

    ref_root_quat_future_b = quat_mul(
        quat_conjugate(robot_root_quat_w),
        ref_root_quat_future_w,
    )
    ref_root_ori_future_b = matrix_from_quat(ref_root_quat_future_b)
    ref_root_ori_future_b = ref_root_ori_future_b[:, :, :2, :]
    if flatten:
        return ref_root_ori_future_b.reshape(command.num_envs, -1)
    return ref_root_ori_future_b.reshape(command.num_envs, command.num_future_frames, -1)


def diff_body_ori_future_local(env, command_name: str, flatten: bool = False) -> torch.Tensor:
    """Compute reference-minus-robot body orientation differences in their respective heading frames.

    Both reference and robot body orientations are first canonicalized by their respective
    heading (yaw-only) root frames, then the relative rotation between them is computed
    as a 6D rotation representation.

    Args:
        command_name: Name of the tracking command term.
        flatten: If True, return shape (num_envs, num_future_frames * num_bodies * 6).

    Returns:
        torch.Tensor: 6D orientation differences,
            shape (num_envs, num_future_frames, num_bodies * 6) or flattened.
    """
    command: commands.TrackingCommand = env.command_manager.get_term(command_name)
    ref_body_quat_future_w = command.body_quat_w_multi_future.view(
        command.num_envs, command.num_future_frames, command.num_bodies, -1
    )

    ref_root_quat_w = command.anchor_quat_w.unsqueeze(1).unsqueeze(2)
    ref_root_quat_w = torch_transform.get_heading_q(ref_root_quat_w)
    ref_root_quat_w = ref_root_quat_w.expand(
        command.num_envs, command.num_future_frames, len(command.cfg.body_names), -1
    )

    robot_body_quat_w = command.robot_body_quat_w.view(command.num_envs, command.num_bodies, -1)

    robot_root_quat_w = command.robot_anchor_quat_w.unsqueeze(1)
    robot_root_quat_w = torch_transform.get_heading_q(robot_root_quat_w)
    robot_root_quat_w = robot_root_quat_w.expand(command.num_envs, len(command.cfg.body_names), -1)

    robot_body_quat_local = quat_mul(
        quat_conjugate(robot_root_quat_w),
        robot_body_quat_w,
    ).unsqueeze(1)
    ref_body_quat_future_local = quat_mul(
        quat_conjugate(ref_root_quat_w),
        ref_body_quat_future_w,
    )

    diff_body_quat_future = quat_mul(
        quat_conjugate(robot_body_quat_local).expand_as(ref_body_quat_future_local),
        ref_body_quat_future_local,
    )
    diff_body_ori_future_local = matrix_from_quat(diff_body_quat_future)
    diff = diff_body_ori_future_local[:, :, :, :2, :]
    if flatten:
        return diff.reshape(command.num_envs, -1)
    return diff.reshape(command.num_envs, command.num_future_frames, -1)


# =============================================================================
# Task stage observation (for staged training)


