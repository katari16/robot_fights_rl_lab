"""Physical integration backends. Viewer poses are read-only copies of these states."""

import os

import mujoco


class MujocoPhysics:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)

    def reset_from_host(self):
        mujoco.mj_forward(self.model, self.data)

    def set_control(self):
        pass

    def step(self):
        mujoco.mj_step(self.model, self.data)


class MjlabPhysics:
    """One shared two-robot world in mjlab's actual GPU Simulation class.

    GigaBrain currently runs on CPU. The host MjData is a mirror for its measured
    observations, the referee and the viewer. Only reset writes qpos to the GPU;
    subsequent steps transfer actuator targets and external forces, never poses.
    """

    def __init__(self, model, device):
        import mujoco_warp
        import torch
        from mjlab.sim import Simulation, SimulationCfg, MujocoCfg

        self.torch = torch
        self.mjwarp = mujoco_warp
        self.device = device
        # Match the released checkpoint's existing physical integration settings.
        opt = model.opt
        cfg = SimulationCfg(
            nconmax=512,
            njmax=2048,
            mujoco=MujocoCfg(
                timestep=opt.timestep,
                integrator="implicitfast",
                cone="pyramidal" if opt.cone == 0 else "elliptic",
                solver="newton",
                iterations=opt.iterations,
                ls_iterations=opt.ls_iterations,
                tolerance=opt.tolerance,
                ls_tolerance=opt.ls_tolerance,
                impratio=opt.impratio,
                gravity=tuple(opt.gravity),
            ),
        )
        self.sim = Simulation(1, cfg, model, device)
        self.model, self.data = model, self.sim.mj_data
        self.readback_mode = os.environ.get("FIGHTER_MJLAB_READBACK", "packed")
        if self.readback_mode not in ("packed", "full"):
            raise ValueError("FIGHTER_MJLAB_READBACK must be packed or full")
        self.readback = None
        if self.readback_mode == "packed":
            from fighter.readback import PackedReadback

            self.readback = PackedReadback(self.sim.wp_data, device)

    def _write(self, field):
        target = getattr(self.sim.data, field)
        value = self.torch.as_tensor(
            getattr(self.data, field), device=self.device, dtype=target.dtype
        )
        target[0].copy_(value)

    def reset_from_host(self):
        self.sim.reset()
        self._write("qpos")
        self._write("qvel")
        self._write("ctrl")
        self.sim.forward()
        self._read()

    def set_control(self):
        self._write("ctrl")
        self._write("xfrc_applied")

    def _read(self):
        # Includes contacts and reordered constraint forces from the GPU solver.
        # CPU mj_forward is deliberately not called: it would recompute forces
        # using a different solver instead of reporting the GPU's actual result.
        snapshot = self.readback.read() if self.readback else self.sim.wp_data
        self.mjwarp.get_data_into(self.data, self.model, snapshot)
        if int(snapshot.nacon.numpy()[0]) > self.sim.wp_data.naconmax:
            raise RuntimeError("mjlab contact capacity exceeded")
        if int(snapshot.nefc.numpy()[0]) > self.sim.wp_data.njmax:
            raise RuntimeError("mjlab constraint capacity exceeded")

    def step(self):
        self.sim.step()
        self._read()


def make_physics(model, backend, device):
    if backend == "mujoco":
        return MujocoPhysics(model)
    if backend == "mjlab":
        return MjlabPhysics(model, device)
    raise ValueError(f"Unknown physics backend: {backend}")
