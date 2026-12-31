"""L01 articulation, using the same URDF importer settings as G1."""

from pathlib import Path

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from giga_brain_wbc.envs.robots.g1 import G1_CYLINDER_MODEL_12_DEX_CFG

L01_ASSET_ROOT = "giga_brain_wbc/assets/l01"
L01_URDF_PATH = f"{L01_ASSET_ROOT}/urdf/l01_29dof.urdf"

# L01 MJCF/deployment order.
L01_JOINT_NAMES = (
    "waist_y_joint",
    "waist_x_joint",
    "waist_z_joint",
    "l_hip_y_joint",
    "l_hip_x_joint",
    "l_hip_z_joint",
    "l_knee_y_joint",
    "l_ankle_y_joint",
    "l_ankle_x_joint",
    "r_hip_y_joint",
    "r_hip_x_joint",
    "r_hip_z_joint",
    "r_knee_y_joint",
    "r_ankle_y_joint",
    "r_ankle_x_joint",
    "l_shoulder_y_joint",
    "l_shoulder_x_joint",
    "l_shoulder_z_joint",
    "l_elbow_y_joint",
    "l_wrist_x_joint",
    "l_wrist_y_joint",
    "l_wrist_z_joint",
    "r_shoulder_y_joint",
    "r_shoulder_x_joint",
    "r_shoulder_z_joint",
    "r_elbow_y_joint",
    "r_wrist_x_joint",
    "r_wrist_y_joint",
    "r_wrist_z_joint",
)

# Native MJCF body order. L01 has one root body plus one body for each
# actuated joint. Fixed head/sensor links are merged so this 30-body contract matches
# pose_aa in existing motion PKLs.
L01_MUJOCO_BODY_NAMES = (
    "torso_link",
    *(name.removesuffix("_joint") + "_link" for name in L01_JOINT_NAMES),
)

# L01 names paired with the 29 outputs of the pretrained G1 policy.
G1_SEMANTIC_L01_JOINT_NAMES = (
    "l_hip_y_joint",  # left_hip_pitch_joint
    "r_hip_y_joint",  # right_hip_pitch_joint
    "waist_z_joint",  # waist_yaw_joint
    "l_hip_x_joint",  # left_hip_roll_joint
    "r_hip_x_joint",  # right_hip_roll_joint
    "waist_x_joint",  # waist_roll_joint
    "l_hip_z_joint",  # left_hip_yaw_joint
    "r_hip_z_joint",  # right_hip_yaw_joint
    "waist_y_joint",  # waist_pitch_joint
    "l_knee_y_joint",
    "r_knee_y_joint",
    "l_shoulder_y_joint",  # left_shoulder_pitch_joint
    "r_shoulder_y_joint",  # right_shoulder_pitch_joint
    "l_ankle_y_joint",  # left_ankle_pitch_joint
    "r_ankle_y_joint",  # right_ankle_pitch_joint
    "l_shoulder_x_joint",  # left_shoulder_roll_joint
    "r_shoulder_x_joint",  # right_shoulder_roll_joint
    "l_ankle_x_joint",  # left_ankle_roll_joint
    "r_ankle_x_joint",  # right_ankle_roll_joint
    "l_shoulder_z_joint",  # left_shoulder_yaw_joint
    "r_shoulder_z_joint",  # right_shoulder_yaw_joint
    "l_elbow_y_joint",
    "r_elbow_y_joint",
    "l_wrist_x_joint",  # left_wrist_roll_joint
    "r_wrist_x_joint",  # right_wrist_roll_joint
    "l_wrist_y_joint",  # left_wrist_pitch_joint
    "r_wrist_y_joint",  # right_wrist_pitch_joint
    "l_wrist_z_joint",  # left_wrist_yaw_joint
    "r_wrist_z_joint",  # right_wrist_yaw_joint
)

# (name, default position, kp, kd, action scale), copied from
# deploy/maker_l01 com.maker.giga_wbc/policy.py::POLICY_PARAMETERS. These values describe the hardware
# position controller; they are independent of the Stage5 network layout.
L01_PARAMETER_ROWS = (
    ("waist_y_joint", 0.0, 108.448, 6.904, 0.230525229),
    ("waist_x_joint", 0.0, 162.672, 10.356, 0.153683486),
    ("waist_z_joint", 0.0, 176.421, 11.231, 0.141706486),
    ("l_hip_y_joint", -0.3, 176.421, 11.231, 0.141706486),
    ("l_hip_x_joint", 0.0, 176.421, 11.231, 0.141706486),
    ("l_hip_z_joint", 0.0, 54.224, 3.452, 0.230525229),
    ("l_knee_y_joint", 0.6, 176.421, 11.231, 0.212559729),
    ("l_ankle_y_joint", -0.3, 33.493, 2.132, 0.373212313),
    ("l_ankle_x_joint", 0.0, 21.771, 1.386, 0.229663314),
    ("r_hip_y_joint", -0.3, 176.421, 11.231, 0.141706486),
    ("r_hip_x_joint", 0.0, 176.421, 11.231, 0.141706486),
    ("r_hip_z_joint", 0.0, 54.224, 3.452, 0.230525229),
    ("r_knee_y_joint", 0.6, 176.421, 11.231, 0.212559729),
    ("r_ankle_y_joint", -0.3, 33.493, 2.132, 0.373212313),
    ("r_ankle_x_joint", 0.0, 21.771, 1.386, 0.229663314),
    ("l_shoulder_y_joint", 0.2, 54.224, 3.452, 0.230525229),
    ("l_shoulder_x_joint", 0.2, 54.224, 3.452, 0.230525229),
    ("l_shoulder_z_joint", 0.0, 16.747, 1.066, 0.37320117),
    ("l_elbow_y_joint", 0.6, 54.224, 3.452, 0.230525229),
    ("l_wrist_x_joint", 0.0, 16.747, 1.066, 0.37320117),
    ("l_wrist_y_joint", 0.0, 16.747, 1.066, 0.37320117),
    ("l_wrist_z_joint", 0.0, 16.747, 1.066, 0.37320117),
    ("r_shoulder_y_joint", 0.2, 54.224, 3.452, 0.230525229),
    ("r_shoulder_x_joint", -0.2, 54.224, 3.452, 0.230525229),
    ("r_shoulder_z_joint", 0.0, 16.747, 1.066, 0.37320117),
    ("r_elbow_y_joint", 0.6, 54.224, 3.452, 0.230525229),
    ("r_wrist_x_joint", 0.0, 16.747, 1.066, 0.37320117),
    ("r_wrist_y_joint", 0.0, 16.747, 1.066, 0.37320117),
    ("r_wrist_z_joint", 0.0, 16.747, 1.066, 0.37320117),
)

L01_DEFAULT_POSITION = {row[0]: row[1] for row in L01_PARAMETER_ROWS}
L01_STIFFNESS = {row[0]: row[2] for row in L01_PARAMETER_ROWS}
L01_DAMPING = {row[0]: row[3] for row in L01_PARAMETER_ROWS}
L01_ACTION_SCALE = {row[0]: row[4] for row in L01_PARAMETER_ROWS}

# Rotor inertias used by the L01 rigid-body model. With a 10 Hz natural
# frequency and damping ratio 2, these values reproduce SONIC_PARAMETERS kp/kd.
# In particular, L01's shoulder-yaw and wrist motors use 0.00424198; the G1
# 5020 value 0.00360973 must not be substituted here.
L01_ARMATURE = {
    "waist_y_joint": 0.0274702,
    "waist_x_joint": 0.0412054,
    "waist_z_joint": 0.044688,
    "l_hip_y_joint": 0.044688,
    "l_hip_x_joint": 0.044688,
    "l_hip_z_joint": 0.0137351,
    "l_knee_y_joint": 0.044688,
    "l_ankle_y_joint": 0.00848397,
    "l_ankle_x_joint": 0.00551458,
    "r_hip_y_joint": 0.044688,
    "r_hip_x_joint": 0.044688,
    "r_hip_z_joint": 0.0137351,
    "r_knee_y_joint": 0.044688,
    "r_ankle_y_joint": 0.00848397,
    "r_ankle_x_joint": 0.00551458,
    "l_shoulder_y_joint": 0.0137351,
    "l_shoulder_x_joint": 0.0137351,
    "l_shoulder_z_joint": 0.00424198,
    "l_elbow_y_joint": 0.0137351,
    "l_wrist_x_joint": 0.00424198,
    "l_wrist_y_joint": 0.00424198,
    "l_wrist_z_joint": 0.00424198,
    "r_shoulder_y_joint": 0.0137351,
    "r_shoulder_x_joint": 0.0137351,
    "r_shoulder_z_joint": 0.00424198,
    "r_elbow_y_joint": 0.0137351,
    "r_wrist_x_joint": 0.00424198,
    "r_wrist_y_joint": 0.00424198,
    "r_wrist_z_joint": 0.00424198,
}

# Limits copied from the L01 deployment URDF bundled with deploy/maker_l01.
L01_EFFORT_LIMIT = {
    "waist_y_joint": 90.0,
    "waist_x_joint": 100.0,
    "waist_z_joint": 150.0,
    "l_hip_y_joint": 150.0,
    "l_hip_x_joint": 150.0,
    "l_hip_z_joint": 45.0,
    "l_knee_y_joint": 150.0,
    "l_ankle_y_joint": 50.0,
    "l_ankle_x_joint": 20.0,
    "r_hip_y_joint": 150.0,
    "r_hip_x_joint": 150.0,
    "r_hip_z_joint": 45.0,
    "r_knee_y_joint": 150.0,
    "r_ankle_y_joint": 50.0,
    "r_ankle_x_joint": 20.0,
    "l_shoulder_y_joint": 45.0,
    "l_shoulder_x_joint": 45.0,
    "l_shoulder_z_joint": 21.0,
    "l_elbow_y_joint": 45.0,
    "l_wrist_x_joint": 21.0,
    "l_wrist_y_joint": 21.0,
    "l_wrist_z_joint": 21.0,
    "r_shoulder_y_joint": 45.0,
    "r_shoulder_x_joint": 45.0,
    "r_shoulder_z_joint": 21.0,
    "r_elbow_y_joint": 45.0,
    "r_wrist_x_joint": 21.0,
    "r_wrist_y_joint": 21.0,
    "r_wrist_z_joint": 21.0,
}
L01_VELOCITY_LIMIT = dict.fromkeys(L01_JOINT_NAMES, 20.0)


def articulation_mapping(joint_names, body_names):
    """Resolve native MotionLib <-> actual imported articulation orders by name."""
    if len(joint_names) != 29 or set(joint_names) != set(L01_JOINT_NAMES):
        raise ValueError("L01 requires exactly its 29 body joints; head joints must be fixed")
    if len(body_names) != 30 or set(body_names) != set(L01_MUJOCO_BODY_NAMES):
        raise ValueError("L01 requires 30 bodies after merging fixed head/sensor joints")
    if body_names[0] != "torso_link":
        raise ValueError("L01's articulation/free root must be torso_link at body index 0")
    return {
        "isaaclab_joints": list(body_names),
        "isaaclab_dof_names": list(joint_names),
        "mujoco_body_names": list(L01_MUJOCO_BODY_NAMES),
        "isaaclab_to_mujoco_dof": [joint_names.index(n) for n in L01_JOINT_NAMES],
        "mujoco_to_isaaclab_dof": [L01_JOINT_NAMES.index(n) for n in joint_names],
        "isaaclab_to_mujoco_body": [body_names.index(n) for n in L01_MUJOCO_BODY_NAMES],
        "mujoco_to_isaaclab_body": [L01_MUJOCO_BODY_NAMES.index(n) for n in body_names],
    }


# Reuse the importer/contact/solver settings, but supply L01's own dynamics.
L01_CFG = G1_CYLINDER_MODEL_12_DEX_CFG.copy()
L01_CFG.spawn.asset_path = str(Path(L01_URDF_PATH).resolve())
L01_CFG.init_state = ArticulationCfg.InitialStateCfg(
    pos=(0.0, 0.0, 1.1),
    joint_pos=dict(L01_DEFAULT_POSITION),
    joint_vel={".*": 0.0},
)
L01_CFG.actuators = {
    "all": ImplicitActuatorCfg(
        joint_names_expr=list(L01_JOINT_NAMES),
        effort_limit_sim=dict(L01_EFFORT_LIMIT),
        velocity_limit_sim=dict(L01_VELOCITY_LIMIT),
        stiffness=dict(L01_STIFFNESS),
        damping=dict(L01_DAMPING),
        armature=dict(L01_ARMATURE),
    )
}
