"""One pinned transfer of the arrays used by MuJoCo-Warp's host mirror.

This changes transport only. The upstream get_data_into routine still handles
contact constraint ordering and populates MjData, including actual GPU forces.
Byte copies preserve integer counters and float values without conversion.
"""

import numpy as np
import warp as wp


# Fields read by mujoco-warp 3.5.0 get_data_into. A missing field raises instead
# of silently falling back to an unmeasured GPU transfer after a version change.
FIELDS = """
contact.worldid ne nf nl solver_niter time energy qpos qvel act qacc_warmstart
ctrl qfrc_applied xfrc_applied eq_active mocap_pos mocap_quat qacc act_dot xpos
xquat xipos xanchor xaxis geom_xpos site_xpos cam_xpos light_xpos light_xdir
subtree_com cdof cinert flexvert_xpos flexedge_length flexedge_velocity
actuator_length actuator_moment crb qLDiagInv ten_velocity actuator_velocity
cvel cdof_dot qfrc_bias qfrc_spring qfrc_damper qfrc_gravcomp qfrc_fluid
qfrc_passive subtree_linvel subtree_angmom actuator_force qfrc_actuator
qfrc_smooth qacc_smooth qfrc_constraint qfrc_inverse contact.dist contact.pos
contact.includemargin contact.friction contact.solref contact.solreffriction
contact.solimp contact.dim contact.geom efc.type efc.id efc.pos efc.margin efc.D
efc.vel efc.aref efc.frictionloss efc.state efc.force cacc cfrc_int cfrc_ext
ten_length ten_J ten_wrapadr ten_wrapnum wrap_obj wrap_xpos sensordata nacon
nefc contact.efc_address qM qLD xmat ximat geom_xmat site_xmat cam_xmat
contact.frame efc.J flexedge_J
""".split()


class HostArray:
    def __init__(self, value):
        self.value = value

    def numpy(self):
        return self.value


class HostView:
    def __init__(self, source, arrays, prefix=""):
        self.source, self.arrays, self.prefix = source, arrays, prefix

    def __getattr__(self, name):
        key = self.prefix + name
        if key in self.arrays:
            return self.arrays[key]
        value = getattr(self.source, name)
        if isinstance(value, wp.array):
            raise RuntimeError(f"GPU readback field is not packed: {key}")
        if any(k.startswith(key + ".") for k in self.arrays):
            return HostView(value, self.arrays, key + ".")
        return value


class PackedReadback:
    def __init__(self, data, device):
        self.device = wp.get_device(device)
        fields, size = [], 0
        # Startup only: obtain NumPy layouts from the upstream arrays.
        for name in FIELDS:
            source = data
            for part in name.split("."):
                source = getattr(source, part)
            layout = source.numpy()
            size = (size + 7) // 8 * 8
            fields.append(
                (name, source, layout.shape, layout.dtype, size, layout.nbytes)
            )
            size += layout.nbytes
        self.buffer = wp.empty(size, dtype=wp.uint8, device=self.device)
        self.host = wp.empty(size, dtype=wp.uint8, device="cpu", pinned=True)
        host_bytes = self.host.numpy()
        self.arrays, self.sources = {}, []
        for name, source, shape, dtype, offset, length in fields:
            self.arrays[name] = HostArray(
                np.ndarray(shape, dtype=dtype, buffer=host_bytes, offset=offset)
            )
            if length:
                raw = wp.array(
                    ptr=source.ptr,
                    shape=(length,),
                    dtype=wp.uint8,
                    device=self.device,
                    copy=False,
                )
                self.sources.append((raw, offset, length))
        with wp.ScopedDevice(self.device), wp.ScopedCapture() as capture:
            for source, offset, length in self.sources:
                wp.copy(self.buffer, source, dest_offset=offset, count=length)
        self.graph = capture.graph
        self.view = HostView(data, self.arrays)

    def read(self):
        with wp.ScopedDevice(self.device):
            wp.capture_launch(self.graph)
            wp.copy(self.host, self.buffer)
            wp.synchronize_stream()
        return self.view
