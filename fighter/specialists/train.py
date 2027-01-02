"""Train an independent G1 tracking policy in the pinned SuperMimic object branch."""

import argparse
import hashlib
import json
import os
import subprocess
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from fighter.specialists import (
    RETARGETED,
    REVISION,
    ROOT,
    SKILLS,
    STORE,
    STRIKES,
    UPSTREAM,
    contact_point,
    run_name,
)

# Joint targets are only used to construct references. Training advances physics.
PAD = (0.075, 0.19, 0.15)
RATE = 50
STEPS = 320_000


def rotation_error(q1, q2):
    """Shortest rotation vector. Keep both branches finite at zero angle."""
    import torch

    w, xyz = q1[..., :1], q1[..., 1:]
    a, b = q2[..., :1], q2[..., 1:]
    real = w * a + (xyz * b).sum(-1, keepdim=True)
    imag = a * xyz - w * b - torch.linalg.cross(xyz, b)
    imag = torch.where(real < 0, -imag, imag)
    s = torch.linalg.vector_norm(imag, dim=-1, keepdim=True)
    angle = 2 * torch.atan2(s, real.abs().clamp_min(1e-20))
    return imag * torch.where(
        s < 1e-6, 2 + angle.square() / 12, angle / s.clamp_min(1e-6)
    )


def pad_errors(box_pos, box_quat, ref_pos, ref_quat):
    v = rotation_error(ref_quat, box_quat)
    return (ref_pos - box_pos).square().sum(-1), v.square().sum(-1)


def reference(skill, tempo, retargeted=False):
    if retargeted:
        if skill not in STRIKES or tempo != 1:
            raise ValueError("Retargeting accepts only strikes at source cadence")
        source = RETARGETED / (skill + ".npz")
        sha = hashlib.sha256(source.read_bytes()).hexdigest()
        info = json.loads((RETARGETED / "manifest.json").read_text())[skill]
        with np.load(source, allow_pickle=False) as archive:
            q = archive["qpos"].astype(float)
            if (
                sha != info["sha256"]
                or archive["fps"].item() != RATE
                or q.shape != (info["frames"], 36)
                or len(q) < 12
                or not np.isfinite(q).all()
                or not np.allclose(q[0], q[-1])
                or not np.allclose(np.linalg.norm(q[:, 3:7], axis=1), 1)
                or info["speed_ratio"] > 1
                or info["support_drift_m"] > 0.002
                or info["floor_overlap_m"] > 0.005
            ):
                raise ValueError("Invalid retargeted strike")
        return q, sha
    if skill not in SKILLS:
        raise ValueError("Unknown legacy reference")
    source = ROOT / "fighter/skills" / (skill + ".npz")
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    report = json.loads((source.parent / "qualification.json").read_text())
    if sha != report["admitted"][skill]["sha256"]:
        raise ValueError("Reference has changed since qualification")
    with np.load(source, allow_pickle=False) as f:
        q = f["qpos"].astype(float)
        if f["fps"].item() != RATE or q.shape[1] != 36 or not np.isfinite(q).all():
            raise ValueError("Invalid source clip")
    if not np.allclose(q[0], q[-1], atol=1e-5) or not 1 <= tempo <= 1.6:
        raise ValueError("The clip needs a nominal entry and exit")
    t = np.arange(len(q))
    at = np.linspace(0, len(q) - 1, round((len(q) - 1) / tempo) + 1)
    out = np.stack([np.interp(at, t, x) for x in q.T], axis=1)
    out[:, 3:7] = Slerp(t, Rotation.from_quat(q[:, [4, 5, 6, 3]]))(at).as_quat()[
        :, [3, 0, 1, 2]
    ]
    return out, sha


def pad_spec(*, boxing=False, size=PAD):
    import mujoco
    from supermimic.envs import box

    spec = mujoco.MjSpec()
    # A neutrally buoyant pad with viscous damping retains the upstream 13D
    # free object state. It has no positional servo or scripted motion.
    body = spec.worldbody.add_body(name=box.BOX_BODY, gravcomp=1.0)
    body.add_joint(name="box_joint", type=mujoco.mjtJoint.mjJNT_FREE, damping=1.8)
    body.add_geom(
        name=box.BOX_GEOM,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=size,
        mass=box.BOX_NOMINAL_MASS,
        friction=(0.8, 0.005, 0.0001),
        condim=3,
        priority=1,
        contype=4 if boxing else 1,
        conaffinity=2 if boxing else 1,
        solref=[0.025, 1.0],
    )
    return spec


def prepare(skill, tempo, destination, retargeted=False):
    from supermimic.data.motion_convert import (
        G1_JOINT_NAMES,
        forward_kinematics,
        load_g1_model,
        resample_motion,
    )

    q, sha = reference(skill, tempo, retargeted)
    limits = json.loads((ROOT / "fighter/mode15_limits.json").read_text())["joints"]
    velocity = np.array([limits[name]["velocity"] for name in G1_JOINT_NAMES])
    motion = resample_motion(q[:, np.r_[0:3, 4:7, 3, 7:36]], RATE, RATE)
    ratio = float(np.max(abs(motion.joint_vel) / velocity))
    if ratio > 1.0:
        raise ValueError("Reference exceeds the mode 15 joint speed screen")
    bodies = forward_kinematics(load_g1_model(), motion)
    link, offset = contact_point(skill)
    i = bodies.body_names.index(link)
    tip = bodies.pos_w[:, i] + Rotation.from_quat(
        bodies.quat_w[:, i][:, [1, 2, 3, 0]]
    ).apply(offset)
    peak = int(tip[:, 0].argmax())
    if skill == "right_knee":
        # Pick the rising pass when the knee crosses the same X on recovery.
        high = np.flatnonzero(tip[:, 2] > tip[:, 2].max() - 0.085)
        peak = int(high[0])
    center = tip[peak].copy()
    pad = PAD
    if skill == "right_knee":
        # A torso sized pad clips the G1 glove even before the knee lifts.
        pad = (0.055, 0.105, 0.065)
        center[0] += pad[0] - 0.012
        center[2] -= 0.055
    else:
        center[0] += pad[0] - 0.05
    # A goal for modest displacement, never a command to the physical object.
    u = np.clip((np.arange(len(q)) - peak + 9) / 16, 0, 1)
    goal = np.tile(center, (len(q), 1))
    goal[:, 0] += 0.16 * u * u * (3 - 2 * u)
    destination.mkdir(parents=True, exist_ok=True)
    data = {
        "fps": np.array([RATE]),
        "joint_names": np.array(G1_JOINT_NAMES),
        "body_names": np.array(bodies.body_names),
    }
    fields = {
        "joint_pos": motion.joint_pos,
        "joint_vel": motion.joint_vel,
        "body_pos_w": bodies.pos_w,
        "body_quat_w": bodies.quat_w,
        "body_lin_vel_w": bodies.lin_vel_w,
        "body_ang_vel_w": bodies.ang_vel_w,
        "object_pos_w": goal,
        "object_quat_w": np.tile([1, 0, 0, 0], (len(q), 1)),
        "object_lin_vel_w": np.gradient(goal, 1 / RATE, axis=0),
        "object_ang_vel_w": np.zeros_like(goal),
    }
    np.savez(
        destination / (skill + ".npz"),
        **data,
        **{k: v.astype(np.float32) for k, v in fields.items()},
    )
    return {
        "name": skill,
        "sha256": sha,
        "tempo": tempo,
        "frames": len(q),
        "peak": peak,
        "speed_ratio": ratio,
        "center": center.tolist(),
        "pad": list(pad),
        "upstream": REVISION,
    }


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def train(
    skill,
    tempo,
    workers,
    steps,
    interval,
    hours,
    entry=False,
    eager=False,
    impact=False,
    retargeted=False,
):
    import torch
    from supermimic.config import TrainConfig
    from supermimic.envs import box
    from supermimic.training.loop import Trainer

    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=UPSTREAM, text=True
        ).strip()
        != REVISION
    ):
        raise ValueError("Expected the pinned upstream revision")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if retargeted and (entry or not impact or tempo != 1):
        raise ValueError("Use --impact --tempo 1 for retargeted strikes")
    if retargeted:
        from fighter.specialists.pad_robot import install

        install()
    run = STORE / (
        ("retargeted_v2_" if retargeted else "") + run_name(skill, entry, impact)
    )
    clips = run / "clips"
    spec = run / "reference.json"
    if retargeted and spec.exists():
        saved = json.loads(spec.read_text())
        if saved["sha256"] != reference(skill, tempo, True)[1]:
            raise ValueError("Existing run uses a different retargeted reference")
    info = prepare(skill, tempo, clips, retargeted)
    if retargeted:
        info["source"] = "retargeted_v2"
        info["pad_contacts"] = "mode15_cad_holoboxing"
    info.update(workers=workers, steps=steps, protocol=1)
    if impact:
        from fighter.specialists import residual

        info.update(
            protocol=2,
            residual=residual.BOUND,
            horizon=residual.HORIZON,
            policy_lr=residual.LR,
            objective="pad_momentum_v1",
        )
    if entry:
        from fighter.specialists.stances import install

        bank = STORE / "stances.npy"
        info["entry_bank"] = hashlib.sha256(bank.read_bytes()).hexdigest()
        install(bank)
    if eager:
        info["eager"] = True
    if spec.exists() and json.loads(spec.read_text()) != info:
        raise ValueError("Incompatible reference or training configuration")
    atomic_json(spec, info)
    print("G1 training", info, torch.cuda.get_device_name(0), flush=True)
    from supermimic.envs.mdp import rewards

    box.get_box_spec = (
        (lambda: pad_spec(boxing=True, size=info["pad"])) if retargeted else pad_spec
    )
    box.box_errors = pad_errors
    rewards.quat_box_minus = rotation_error
    cfg = TrainConfig()
    cfg.run_name = run.name
    cfg.log_root = STORE
    cfg.seed = 57 + STRIKES.index(skill)
    cfg.data.npz_dir = clips
    cfg.env.num_envs = workers
    cfg.env.box = True
    cfg.env.anchor_obs = True
    cfg.env.anchor_ori_only = True
    cfg.env.policy_box_obs = False
    cfg.env.box_term_start_step = 0
    cfg.env.sampling_mode = "uniform"
    cfg.env.replay_capacity = 256
    cfg.wm_trainer.batch_size = 512
    cfg.wm_trainer.batches_per_update = 5
    cfg.policy_trainer.batch_size = 1024
    if impact:
        cfg.policy_trainer.horizon = residual.HORIZON
        cfg.policy_trainer.lr = cfg.policy_trainer.critic_lr = residual.LR
    if eager:
        cfg.wm_trainer.compile = cfg.policy_trainer.compile = None
    cfg.world_model.hidden = (1024, 1024, 1024)
    cfg.policy.encoder_hidden = (512, 512, 256)
    cfg.policy.decoder_hidden = (512, 512, 256)
    cfg.schedule.total_iterations = steps
    cfg.schedule.checkpoint_interval = interval
    cfg.schedule.log_interval = 50
    cfg.schedule.max_hours = hours
    checkpoint = run / "ckpt_latest.pt"
    for path in (checkpoint, run / "ckpt_previous.pt"):
        if path.is_file():
            cfg.resume = path
            break

    class Session(Trainer):
        def act(self, obs):
            output = super().act(obs)
            if not torch.isfinite(output).all():
                raise FloatingPointError(
                    f"Nonfinite action at iteration {self.iteration}"
                )
            if self.iteration % 50 == 0 and (
                (STORE / "STOP").exists()
                or (STORE.parent / "state_league/STOP").exists()
            ):
                self.save()
                raise SystemExit("Paused at user request")
            return output

        def save(self, name="ckpt_latest.pt"):
            # Publish one atomic restart point and keep the previous one.
            if name != "ckpt_latest.pt":
                return
            for model in (self.wm, self.critic, self.policy):
                if not all(torch.isfinite(p).all() for p in model.parameters()):
                    raise FloatingPointError(
                        "Refusing to overwrite the last finite checkpoint"
                    )
            super().save("ckpt_next.pt")
            if checkpoint.exists():
                os.replace(checkpoint, run / "ckpt_previous.pt")
            os.replace(run / "ckpt_next.pt", checkpoint)
            export(self, run, info)
            atomic_json(
                run / "progress.json",
                {
                    "iteration": self.iteration,
                    "updates": self.num_updates,
                    "frames": self.iteration * workers,
                    "updated": int(time.time()),
                    "complete": self.iteration >= steps,
                },
            )
            print("Saved", skill, self.iteration, flush=True)

    session = Session(cfg)
    if impact:
        residual.install(session, skill, info["pad"])
    session.run()


def export(trainer, run, info):
    """Export a non-pickled inference snapshot plus a direct policy parity vector."""
    import torch

    robot = trainer.env.scene["robot"]
    term = trainer.env.action_manager.get_term("joint_pos")
    names = list(robot.joint_names)
    if list(term.target_names) != names:
        raise ValueError("Unexpected action order")
    q0 = robot.data.default_joint_pos[0].detach()
    scale = (
        term._scale[0]
        if torch.is_tensor(term._scale)
        else torch.full_like(q0, term._scale)
    )
    lib = trainer.lib
    with torch.no_grad():
        frames = torch.arange(lib.num_frames, device=trainer.device)
        goals = lib.goal_window(frames, 10)
        obs = torch.linspace(-0.4, 0.4, 930, device=trainer.device)[None]
        anchor = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], device=trainer.device)
        result = trainer.policy(obs, torch.cat([goals[:1], anchor], dim=-1))
        values = {
            **trainer.policy.state_dict(),
            "q0": q0,
            "action_scale": scale,
            "goals": goals,
            "test_obs": obs,
            "test_action": result,
        }
        arrays = {k: t.detach().cpu().numpy() for k, t in values.items()}
    with np.load(run / "clips" / (info["name"] + ".npz"), allow_pickle=False) as clip:
        if names != clip["joint_names"].tolist():
            raise ValueError("Incompatible specialist joint order")
        arrays["torso"] = clip["body_quat_w"][
            :, clip["body_names"].tolist().index("torso_link")
        ]
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise FloatingPointError("Invalid actor snapshot")
    temp = run / "actor.tmp"
    with temp.open("wb") as file:
        np.savez(
            file,
            **arrays,
            joints=names,
            iteration=trainer.iteration,
            reference=json.dumps(info),
        )
    os.replace(temp, run / "actor.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("skill", choices=STRIKES)
    p.add_argument("--retargeted", action="store_true")
    p.add_argument("--tempo", type=float, default=1.30)
    p.add_argument("--workers", type=int, default=1024)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--interval", type=int, default=1000)
    p.add_argument("--hours", type=float, default=24.0)
    p.add_argument("--entry", action="store_true")
    p.add_argument("--impact", action="store_true")
    p.add_argument(
        "--eager", action="store_true", help="Disable Torch compilation for diagnostics"
    )
    args = p.parse_args()
    train(**vars(args))
