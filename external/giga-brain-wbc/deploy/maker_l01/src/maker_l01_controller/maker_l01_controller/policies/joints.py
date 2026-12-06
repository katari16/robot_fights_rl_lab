"""Named joint layout used by the standalone maker_l01 policies."""

from maker_l01_controller.framework.joints import JointLayout, JointParameterSet


POLICY_JOINTS = JointLayout(
    (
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
    ),
    label="L01 29-joint policy",
)

ISAAC_JOINTS = POLICY_JOINTS.select(
    (
        "l_shoulder_y_joint", "r_shoulder_y_joint", "waist_y_joint",
        "l_shoulder_x_joint", "r_shoulder_x_joint", "waist_x_joint",
        "l_shoulder_z_joint", "r_shoulder_z_joint", "waist_z_joint",
        "l_elbow_y_joint", "r_elbow_y_joint", "l_hip_y_joint",
        "r_hip_y_joint", "l_wrist_x_joint", "r_wrist_x_joint",
        "l_hip_x_joint", "r_hip_x_joint", "l_wrist_y_joint",
        "r_wrist_y_joint", "l_hip_z_joint", "r_hip_z_joint",
        "l_wrist_z_joint", "r_wrist_z_joint", "l_knee_y_joint",
        "r_knee_y_joint", "l_ankle_y_joint", "r_ankle_y_joint",
        "l_ankle_x_joint", "r_ankle_x_joint",
    ),
    label="L01 Isaac AMP policy",
)

# Keep the original AMP model's parameter order; named bindings map it to the
# simulator's joint order at the platform boundary.
ISAAC_PARAMETERS = JointParameterSet.from_rows(
    ISAAC_JOINTS,
    (
        ("l_shoulder_y_joint", 0.2, 54.224, 3.452, 0.231),
        ("r_shoulder_y_joint", 0.2, 54.224, 3.452, 0.231),
        ("waist_y_joint", 0.0, 108.448, 6.904, 0.231),
        ("l_shoulder_x_joint", 0.2, 54.224, 3.452, 0.231),
        ("r_shoulder_x_joint", -0.2, 54.224, 3.452, 0.231),
        ("waist_x_joint", 0.0, 162.672, 10.356, 0.154),
        ("l_shoulder_z_joint", 0.0, 16.747, 1.066, 0.373),
        ("r_shoulder_z_joint", 0.0, 16.747, 1.066, 0.373),
        ("waist_z_joint", 0.0, 176.421, 11.231, 0.213),
        ("l_elbow_y_joint", 0.6, 54.224, 3.452, 0.231),
        ("r_elbow_y_joint", 0.6, 54.224, 3.452, 0.231),
        ("l_hip_y_joint", -0.3, 176.421, 11.231, 0.213),
        ("r_hip_y_joint", -0.3, 176.421, 11.231, 0.213),
        ("l_wrist_x_joint", 0.0, 16.747, 1.066, 0.373),
        ("r_wrist_x_joint", 0.0, 16.747, 1.066, 0.373),
        ("l_hip_x_joint", 0.0, 176.421, 11.231, 0.213),
        ("r_hip_x_joint", 0.0, 176.421, 11.231, 0.213),
        ("l_wrist_y_joint", 0.0, 16.747, 1.066, 0.373),
        ("r_wrist_y_joint", 0.0, 16.747, 1.066, 0.373),
        ("l_hip_z_joint", 0.0, 54.224, 3.452, 0.231),
        ("r_hip_z_joint", 0.0, 54.224, 3.452, 0.231),
        ("l_wrist_z_joint", 0.0, 16.747, 1.066, 0.373),
        ("r_wrist_z_joint", 0.0, 16.747, 1.066, 0.373),
        ("l_knee_y_joint", 0.6, 176.421, 11.231, 0.213),
        ("r_knee_y_joint", 0.6, 176.421, 11.231, 0.213),
        ("l_ankle_y_joint", -0.3, 33.493, 2.132, 0.373),
        ("r_ankle_y_joint", -0.3, 33.493, 2.132, 0.373),
        ("l_ankle_x_joint", 0.0, 21.771, 1.386, 0.230),
        ("r_ankle_x_joint", 0.0, 21.771, 1.386, 0.230),
    ),
)

__all__ = ["ISAAC_JOINTS", "ISAAC_PARAMETERS", "POLICY_JOINTS"]
