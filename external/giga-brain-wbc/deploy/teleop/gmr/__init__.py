"""Shared General Motion Retargeting (GMR), vendored from YanjieZe/GMR (MIT).

This directory mirrors the upstream repository: ``general_motion_retargeting``
is the library package and ``LICENSE`` carries the upstream MIT license. Robot
descriptions stay with their deployment adapters (``deploy/unitree_g1`` and
``deploy/maker_l01``). The re-exports keep
``from deploy.teleop.gmr import GeneralMotionRetargeting`` working.
"""

from .general_motion_retargeting import (
    IK_CONFIG_DICT,
    IK_CONFIG_ROOT,
    ROBOT_BASE_DICT,
    ROBOT_XML_DICT,
    VIEWER_CAM_DISTANCE_DICT,
    GeneralMotionRetargeting,
)

__all__ = [
    "GeneralMotionRetargeting",
    "IK_CONFIG_DICT",
    "IK_CONFIG_ROOT",
    "ROBOT_BASE_DICT",
    "ROBOT_XML_DICT",
    "VIEWER_CAM_DISTANCE_DICT",
]
