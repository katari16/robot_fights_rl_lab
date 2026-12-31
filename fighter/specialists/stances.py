"""Sample simulated GigaBrain stance states for the independent entry experiment."""

import hashlib

import numpy as np
from scipy.spatial.transform import Rotation

from fighter.specialists import STORE


def record(path):
    from fighter.world import World

    world = World(robot_model="boxing_agile", robot_contacts=False)
    states = []
    for seed in range(1_700_000_000, 1_700_000_016):
        world.reset(parallel=True, actuator_seed=seed)
        rng = np.random.default_rng(seed)
        pushes = rng.uniform([-9, -18, 0], [9, 18, 0], size=(2, 3))
        for tick in range(80):
            q = world.step(pushes if 38 <= tick < 44 else None).reshape(2, 36)
            if tick not in (43, 48, 54, 60, 67, 73, 79):
                continue
            for i, v in enumerate(world.data.qvel.reshape(2, 35)):
                pose = q[i].copy()
                pose[0] += 1.05 if i == 0 else -1.05
                rotation = Rotation.from_quat(pose[[4, 5, 6, 3]])
                if (
                    pose[2] < 0.68
                    or rotation.as_matrix()[2, 2] < 0.978
                    or np.linalg.norm(v[:2]) > 0.35
                ):
                    continue
                # MuJoCo stores free-joint angular velocity locally. mjlab's
                # write_root_state_to_sim takes both velocities in world axes.
                states.append(np.r_[pose, v[:3], rotation.apply(v[3:6]), v[6:]])
    rows = np.asarray(states, dtype=np.float32)
    if len(rows) < 100 or not np.isfinite(rows).all():
        raise ValueError("Insufficient valid GigaBrain entries")
    if path.exists():
        raise FileExistsError("Keep the original entry bank for paired comparisons")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as file:
        np.save(file, rows, allow_pickle=False)
    print("GigaBrain states", rows.shape, hashlib.sha256(path.read_bytes()).hexdigest())


def install(path):
    """Mix a third of stance starts into the default random reference resets."""
    import torch
    from supermimic.envs.mdp import commands

    bank = np.load(path, allow_pickle=False)
    if bank.ndim != 2 or bank.shape[1] != 71 or not np.isfinite(bank).all():
        raise ValueError("Invalid GigaBrain stance bank")

    class EntryCommand(commands.MultiClipMotionCommand):
        def _sample_frames(self, n):
            frames = super()._sample_frames(n)
            frames[: n // 3] = 0
            return frames

        def _write_reference_state_to_sim(
            self, env_ids, root_pos, root_ori, lin, ang, joint, vel
        ):
            if not hasattr(self, "bank"):
                self.bank = torch.as_tensor(bank, device=self.device)
            # Deterministic reference evaluation must still use upstream resets.
            count = len(env_ids) // 3 if self.use_bank else 0
            if count:
                ids = env_ids[:count]
                rows = self.bank[
                    torch.randint(len(self.bank), (count,), device=self.device)
                ]
                root_pos[:count] = rows[:, :3] + self._env.scene.env_origins[ids]
                root_ori[:count] = rows[:, 3:7]
                joint[:count] = rows[:, 7:36]
                lin[:count] = rows[:, 36:39]
                ang[:count] = rows[:, 39:42]
                vel = vel.clone()
                vel[:count] = rows[:, 42:]
            super()._write_reference_state_to_sim(
                env_ids, root_pos, root_ori, lin, ang, joint, vel
            )

        use_bank = False

        def _resample_command(self, env_ids):
            # Shuffle the reset subset so the same domains do not always start at entry.
            ids = env_ids[torch.randperm(len(env_ids), device=self.device)]
            self.use_bank = True
            try:
                super()._resample_command(ids)
            finally:
                self.use_bank = False

    commands.MultiClipMotionCommand = EntryCommand


if __name__ == "__main__":
    record(STORE / "stances.npy")
