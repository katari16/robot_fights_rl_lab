"""Vendored General Motion Retargeting (GMR), adapted from YanjieZe/GMR (MIT).

The module keeps the upstream package layout and API. Only the solver is
imported eagerly; the optional viewer/kinematics helpers remain available as
submodules so importing GMR does not pull their extra dependencies.
"""

from .motion_retarget import GeneralMotionRetargeting
from .params import IK_CONFIG_DICT, IK_CONFIG_ROOT, ROBOT_BASE_DICT, ROBOT_XML_DICT, VIEWER_CAM_DISTANCE_DICT

__all__ = [
    "GeneralMotionRetargeting",
    "IK_CONFIG_DICT",
    "IK_CONFIG_ROOT",
    "ROBOT_BASE_DICT",
    "ROBOT_XML_DICT",
    "VIEWER_CAM_DISTANCE_DICT",
]
