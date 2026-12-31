"""Robot registries for the vendored General Motion Retargeting package.

The layout mirrors YanjieZe/GMR: ``ik_configs/`` holds the human-to-robot
mappings, while each robot description stays with its deployment adapter.
"""

import pathlib

HERE = pathlib.Path(__file__).parent
IK_CONFIG_ROOT = HERE / "ik_configs"

# deploy/teleop/gmr/general_motion_retargeting -> repository root.
REPO_ROOT = HERE.parents[3]
ASSET_ROOT = REPO_ROOT / "deploy"

ROBOT_XML_DICT = {
    "unitree_g1": (ASSET_ROOT / "unitree_g1" / "assets" / "retargeting" / "g1_mocap_29dof.xml"),
    "maker_l01": (ASSET_ROOT / "maker_l01" / "assets" / "maker_l01" / "xml" / "maker_l01.xml"),
}

IK_CONFIG_DICT = {
    # PICO / XRoboToolkit input.
    "xrobot": {
        "unitree_g1": IK_CONFIG_ROOT / "xrobot_to_g1.json",
        "maker_l01": IK_CONFIG_ROOT / "xrobot_to_l01.json",
    },
    # Offline SMPL body input.
    "smpl": {
        "maker_l01": IK_CONFIG_ROOT / "smpl_to_l01.json",
    },
}

ROBOT_BASE_DICT = {
    "unitree_g1": "pelvis",
    "maker_l01": "torso_link",
}

VIEWER_CAM_DISTANCE_DICT = {
    "unitree_g1": 2.0,
    "maker_l01": 3.0,
}
