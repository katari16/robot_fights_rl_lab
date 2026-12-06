"""Compatibility IDL for Unitree's ``rt/odostate`` topic.

Upstream ``unitree_sdk2_python`` does not ship this generated module. The
definition matches Unitree SDK2's ``unitree_hg/msg/dds_/OdoState_.idl``
(BSD-3-Clause) so the simulator can publish the same topic as the real robot.
"""

from dataclasses import dataclass

import cyclonedds.idl as idl
import cyclonedds.idl.annotations as annotate
import cyclonedds.idl.types as types


@dataclass
@annotate.final
@annotate.autoid("sequential")
class OdoState_(idl.IdlStruct, typename="unitree_hg.msg.dds_.OdoState_"):
    version: types.array[types.uint32, 2]
    tick: types.uint32
    position: types.array[types.float32, 3]
    orientation: types.array[types.float32, 4]  # quaternion [x, y, z, w]
    linear_velocity: types.array[types.float32, 3]
    angular_velocity: types.array[types.float32, 3]
    crc: types.uint32


def unitree_hg_msg_dds__OdoState_() -> OdoState_:
    return OdoState_(
        [0, 0],
        0,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        0,
    )
