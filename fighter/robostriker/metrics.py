"""Independent rollout measurements, collected before automatic resets.

Engagement and uprightness follow the published formulas. Strike segmentation
is an explicit local convention because the preview has no benchmark driver.
Only filtered wrist-to-opponent-torso force counts as a landed strike here.
"""

from __future__ import annotations

import json
from pathlib import Path
import torch


class RolloutMetrics:
    def __init__(self, env, output: Path):
        self.n = env.num_envs
        self.device = env.device
        self.output = output
        self.agents = ("robot_A", "robot_B")
        self.steps = torch.zeros(self.n, device=self.device, dtype=torch.long)
        self.sums = torch.zeros((self.n, 2, 6), device=self.device)
        self.active = torch.zeros((self.n, 2, 2), device=self.device, dtype=torch.bool)
        self.hit = torch.zeros_like(self.active)
        self.age = torch.zeros_like(self.active, dtype=torch.long)
        self.previous_torque = None
        self.total_sums = torch.zeros((2, 6), device=self.device)
        self.hand_totals = torch.zeros((2, 2, 2), device=self.device)
        self.hand_sums = torch.zeros((self.n, 2, 2, 2), device=self.device)
        self.total_steps = 0
        self.bouts = []
        self.max_force = 0.0
        self.minimum_height = [float("inf"), float("inf")]
        self.latest = None
        self.wrists = [env.scene[a].body_names.index(n) for a in self.agents[:1] for n in ("left_wrist_yaw_link", "right_wrist_yaw_link")]
        self.torso = env.scene["robot_A"].body_names.index("torso_link")

    def update(self, env):
        robots = [env.scene[a] for a in self.agents]
        positions = torch.stack([r.data.root_pos_w for r in robots], dim=1)
        quat = torch.stack([r.data.root_quat_w for r in robots], dim=1)
        gravity = torch.stack([r.data.projected_gravity_b for r in robots], dim=1)
        torque = torch.stack([r.data.applied_torque for r in robots], dim=1)
        delta = positions[:, [1, 0], :2] - positions[:, :, :2]
        distance = delta.norm(dim=-1)
        # World-space local +X axis for wxyz quaternions.
        w, x, y, z = quat.unbind(-1)
        forward = torch.stack((1 - 2 * (y*y + z*z), 2 * (x*y + w*z)), dim=-1)
        facing = (torch.nn.functional.normalize(forward, dim=-1) * torch.nn.functional.normalize(delta, dim=-1)).sum(-1)
        engagement = ((distance >= 0.5) & (distance <= 1.2) & (facing > 0.9)).float()
        g = gravity.clone()
        g[:, :, 2] += 1
        upright = torch.exp(-g.square().sum(-1))
        torque_change = torch.zeros_like(upright) if self.previous_torque is None else (torque - self.previous_torque).abs().mean(-1)
        torque_change[self.steps == 0] = 0
        self.previous_torque = torque.clone()
        hand_pos = torch.stack([r.data.body_pos_w[:, self.wrists] for r in robots], dim=1)
        hand_vel = torch.stack([r.data.body_lin_vel_w[:, self.wrists] for r in robots], dim=1)
        torso_vel = torch.stack([r.data.body_lin_vel_w[:, self.torso] for r in robots], dim=1)
        target = torch.stack([r.data.body_pos_w[:, self.torso] for r in robots[::-1]], dim=1)
        direction = torch.nn.functional.normalize(target[:, :, None] - hand_pos, dim=-1)
        speed = ((hand_vel - torso_vel[:, :, None]) * direction).sum(-1)
        # Force matrices identify the actual contact pair, unlike coincident
        # net forces on two unrelated bodies.
        forces = torch.stack([
            env.scene[f"contact_sensor_{other}_torso"].data.force_matrix_w[:, 0].norm(dim=-1)
            for other in self.agents[::-1]
        ], dim=1)
        begins = (~self.active) & (speed > 0.75) & (distance[:, :, None] <= 1.2)
        self.active |= begins
        self.age[self.active] += 1
        first_contacts = self.active & ~self.hit & (forces > 10)
        self.hit |= first_contacts
        ends = self.active & ((speed < 0) | (self.age >= 40) | env.reset_buf[:, None, None])
        hand_hits = ends & self.hit
        attempts = ends.sum(-1).float()
        hits = hand_hits.sum(-1).float()
        hand_values = torch.stack((ends, hand_hits), dim=-1).float()
        self.hand_totals += hand_values.sum(0)
        self.hand_sums += hand_values
        self.active[ends] = False
        self.age[ends] = 0
        self.hit[ends] = False
        contact = (forces > 10).any(-1).float()
        values = torch.stack((engagement, upright, torque_change, attempts, hits, contact), dim=-1)
        self.steps += 1
        self.sums += values
        self.total_sums += values.sum(0)
        self.total_steps += self.n
        self.max_force = max(self.max_force, forces.max().item())
        for i in range(2):
            self.minimum_height[i] = min(self.minimum_height[i], positions[:, i, 2].min().item())
        self.latest = {"positions": positions, "torque": torque, "forces": forces, "engagement": engagement,
                       "completed_attempts": attempts, "landed_attempts": hits,
                       "first_contacts_by_hand": first_contacts.float(),
                       "completed_by_hand": ends.float(), "landed_by_hand": hand_hits.float(),
                       "upright": upright}
        done = env.reset_buf.nonzero().flatten()
        if done.numel():
            sums = self.sums[done].cpu().tolist()
            lengths = self.steps[done].cpu().tolist()
            hand_sums = self.hand_sums[done].cpu().tolist()
            flags = [{k: v[done].cpu().tolist() for k, v in env.extras[a]["dones"].items()} for a in self.agents]
            records = []
            for j, index in enumerate(done.cpu().tolist()):
                reasons = [{k: bool(v[j]) for k, v in side.items()} for side in flags]
                falls = [side.get("falldone", False) for side in reasons]
                record = {"env": index, "steps": lengths[j], "seconds": lengths[j] * env.step_dt, "termination": reasons,
                          "outcome_A": "draw" if falls[0] == falls[1] else ("loss" if falls[0] else "win"), "sums": sums[j],
                          "hand_sums": hand_sums[j]}
                records.append(record)
            with (self.output / "bouts.jsonl").open("a") as f:
                for record in records:
                    f.write(json.dumps(record) + "\n")
            self.bouts.extend(records)
            self.steps[done] = 0
            self.sums[done] = 0
            self.hand_sums[done] = 0
            self.active[done] = False
            self.hit[done] = False
            self.age[done] = 0

    def report(self):
        sums = self.total_sums.cpu().tolist()
        hands = self.hand_totals.cpu().tolist()
        return {
            "rule_set": "release: pelvis below 0.3m; 50s timeout; 5s continuous-contact timeout",
            "strike_definition": "local: wrist closing speed >0.75m/s within 1.2m; ends on retraction or 40 ticks; filtered torso force >10N",
            "paper_parity": False,
            "completed_bouts": len(self.bouts),
            "outcomes_A": {k: sum(b["outcome_A"] == k for b in self.bouts) for k in ("win", "draw", "loss")},
            "agents": [{
                "engagement_rate": s[0] / max(1, self.total_steps),
                "base_orientation_stability": s[1] / max(1, self.total_steps),
                "estimated_torque_mean_abs_change_Nm": s[2] / max(1, self.total_steps),
                "attempts": int(s[3]), "landed_attempts": int(s[4]),
                "landing_rate": s[4] / s[3] if s[3] else None,
                "contact_time_fraction": s[5] / max(1, self.total_steps),
                "minimum_pelvis_height_m": self.minimum_height[i],
                "hands": {name: {"attempts": int(h[0]), "landed": int(h[1])}
                          for name, h in zip(("left", "right"), hands[i])},
            } for i, s in enumerate(sums)],
            "peak_filtered_torso_force_N": self.max_force,
        }
