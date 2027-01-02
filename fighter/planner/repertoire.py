"""Independent, simulation-only G1 references for the 33 categorical commands."""

import hashlib

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from fighter.specialists.mirror import reflect

from . import CLIPS
from .boxing import PUNCHES, match_reward
from .task import Match
from .tracker import clips

VERSION = "rsl.g1.combat33.v1"
TRAVEL = "uppercut_margin_v1"
COMMANDS = (
    "continue",
    "neutral",
    "forward",
    "backward",
    "strafe_left",
    "strafe_right",
    "turn_left",
    "turn_right",
    "forward_turn_left",
    "forward_turn_right",
    "backward_turn_left",
    "backward_turn_right",
    "strafe_left_turn_left",
    "strafe_left_turn_right",
    "strafe_right_turn_left",
    "strafe_right_turn_right",
    "left_side_kick",
    "left_front_kick",
    "right_side_kick",
    "right_knee",
    "left_hook",
    "left_jab",
    "double_uppercut",
    "right_hook",
    "right_jab",
    "left_jab_right_uppercut",
    "six_punch",
    "run_and_punch",
    "left_right_jab",
    "left_right_hook",
    "left_hook_right_jab",
    "double_hook",
    "emote",
)
# Internal indices 0..10 retain the old mapping for the two trained jab residuals.
EXTRA = (
    *COMMANDS[8:21],
    "right_hook",
    "left_uppercut",
    "right_uppercut",
    "left_body_hook",
    "rush",
    "emote",
    "neutral",
)
NAMES = (*CLIPS, *EXTRA)
PLANS = (
    (),
    ("neutral",),
    *[
        (name,)
        for name in (
            "step_forward",
            "step_back",
            "step_left",
            "step_right",
            "turn_left",
            "turn_right",
        )
    ],
    *((name,) for name in COMMANDS[8:21]),
    ("left_punch",),
    ("left_uppercut", "right_uppercut"),
    ("right_hook",),
    ("right_punch",),
    ("left_punch", "right_uppercut"),
    (
        "left_hook",
        "right_hook",
        "left_punch",
        "right_punch",
        "left_hook",
        "right_punch",
    ),
    ("rush",),
    ("left_punch", "right_punch"),
    ("left_hook", "right_hook"),
    ("left_hook", "right_punch"),
    ("left_body_hook", "left_hook"),
    ("emote",),
)
# Leg roles are disjoint from the glove roles. Six is the knee region of the right shin.
LIMB = {
    "rush": 2,
    "left_punch": 2,
    "right_punch": 3,
    "left_hook": 2,
    "right_hook": 3,
    "left_body_hook": 2,
    "left_uppercut": 2,
    "right_uppercut": 3,
    "left_side_kick": 5,
    "left_front_kick": 5,
    "right_side_kick": 4,
    "right_knee": 6,
}
DIRECTIONS = (
    (0, 0, 0),
    (0, 0, 0),
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
    (1, 0, 1),
    (1, 0, -1),
    (-1, 0, 1),
    (-1, 0, -1),
    (0, 1, 1),
    (0, 1, -1),
    (0, -1, 1),
    (0, -1, -1),
)
# Each row specifies load, follow through, elbow extension, shoulder roll and pitch.
SWING = (0.29, 0.43, 0.72, 0.69, -1.34)


def curve(t, values):
    return PchipInterpolator(np.linspace(0, 1, len(values)), values, axis=0)(t)


def smooth(t):
    x = np.clip(t, 0, 1)
    return x * x * (3 - 2 * x)


def pack(motion):
    return np.column_stack(
        (motion["body_pos"], motion["body_quat"], motion["joint_pos"])
    )


def swing(base, params=SWING, kind="hook", frames=42):
    """Load on bent knees, turn the waist, then retract the arm as the hips unwind."""
    load, turn, reach, roll, pitch, *extra = params
    yaw, flare, lean = extra or (-0.03, 0.91, 0.08)
    q = np.tile(base, (frames, 1))
    t = np.linspace(0, 1, frames)
    j = q[:, 7:]
    arm = j[:, 15:19]
    rest = arm[0].copy()
    phase = np.array([0, 0.19, 0.32, 0.49, 0.59, 0.79, 1])
    if kind == "uppercut":
        poses = [
            rest,
            [-0.04, 0.26, 0.12, 0.48],
            [-0.28, 0.19, 0.12, 0.63],
            [-1.03, 0.15, -0.02, 0.52],
            [-1.22, 0.19, -0.04, 0.21],
            [-0.55, 0.24, 0.05, -0.27],
            rest,
        ]
        load, turn = 0.15, 0.27
    else:
        body = kind == "body"
        poses = [
            rest,
            [-0.24, 0.46, 0.24, -0.34],
            [-0.77, flare, 0.26, -0.19],
            [pitch + (0.39 if body else 0), roll, yaw, reach],
            [
                pitch + 0.14 + (0.35 if body else 0),
                roll * 0.69,
                yaw - 0.29,
                reach * 0.88,
            ],
            [-0.51, 0.30, -0.04, -0.35],
            rest,
        ]
    arm[:] = PchipInterpolator(phase, poses, axis=0)(t)
    twist = PchipInterpolator(
        phase, [0, load * 0.74, load, -turn * 0.62, -turn, -turn * 0.38, 0]
    )(t)
    j[:, 12] += twist
    dip = curve(t, [0, 0.09 if kind != "uppercut" else 0.18, 0.025, 0.014, 0])
    for offset in (0, 6):
        j[:, offset] -= dip * 0.48
        j[:, offset + 3] += dip
        j[:, offset + 4] -= dip * 0.52
    j[:, 14] += curve(t, [0, lean, lean * 0.55, -0.01, 0])
    j[:, 13] += curve(t, [0, -0.045, 0.04, 0.025, 0])
    hide = curve(t, [0, 1, 1, 0.65, 0])
    j[:, 22] -= 0.15 * hide
    j[:, 25] -= 0.34 * hide
    return q


def leg(source, kind, params):
    """Reuse the actual single support phase and taper both ends back into guard."""
    q = source[34:177].copy()
    t = np.arange(len(q)) + 34
    j = q[:, 7:]
    w = smooth((t - 60) / 22) * smooth((144 - t) / 24)
    roll, yaw, pitch, knee, twist, tempo, *timing = params
    j[:, 7] -= roll * w
    j[:, 8] -= yaw * w
    if kind == "knee":
        j[:, 9] += w * (knee - j[:, 9])
        j[:, 6] += w * (pitch - j[:, 6])
    else:
        j[:, 6] += w * pitch
        j[:, 9] += knee * w * smooth((t - 77) / 14) * smooth((126 - t) / 15)
    j[:, 12] += twist * w
    # Shorten the extension plateau independently of chamber and landing.
    skip = timing[0] if timing else 0
    phase = np.linspace(t[0], t[-1] - skip, round((len(q) - skip) / tempo))
    phase += skip * smooth((phase - 87) / (36 - skip))
    q = PchipInterpolator(t, q, axis=0)(phase)
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    return q


def moving(source, direction):
    q = source.copy()
    t = smooth((np.arange(len(q)) - 11) / 49)
    yaw = t * 0.245 * direction
    rot = Rotation.from_euler("z", yaw)
    q[:, 3:7] = (rot * Rotation.from_quat(q[:, [4, 5, 6, 3]])).as_quat()[
        :, [3, 0, 1, 2]
    ]
    q[:, :3] = q[:1, :3] + Rotation.from_euler("z", yaw * 0.5).apply(
        q[:, :3] - q[:1, :3]
    )
    for leg in (0, 6):
        swing = np.clip(q[0, 7 + leg] - q[:, 7 + leg], -0.32, 0.32)
        q[:, 9 + leg] += direction * 0.42 * swing
    return q


HOOKS = {
    "left_hook": (0.533, 1.118, 1.16, 0.231, -1.385, -0.069, 0.757, 0.165, 37),
    "right_hook": (0.484, 1.015, 0.921, 0.551, -1.026, -0.845, 0.701, 0.136, 32),
}
REVISED_RIGHT_HOOK = (0.622, 1.12, 0.83, 0.43, -1.11, -0.97, 0.72, 0.131, 35)
LEGS = {
    "left_front_kick": (-0.097, -0.19, -0.116, -0.329, -0.242, 1.234, 10),
    "left_side_kick": (0.294, 0.44, -0.126, -0.32, 0.016, 1.237, 13),
    "right_side_kick": (0.328, 0.398, -0.123, -0.328, 0.054, 1.373),
    "right_knee": (0.095, 0.12, -1.941, 2.114, -0.065, 1.283, 17),
}


def rush(stride, hook, offset=38, frames=86):
    # Load the arm on the approach and finish the swing while still stepping.
    q = stride[np.linspace(0, len(stride) - 1, frames).round().astype(int)]
    q[:, 22:] = hook[0, 22:]
    w = curve(np.linspace(0, 1, offset), [0, 1, 1, 0])
    q[:offset, [22, 29]] += w[:, None] * 0.32
    q[:offset, [25, 32]] -= w[:, None] * 0.37
    q[offset : offset + len(hook), 19:] = hook[:, 19:]
    return q


def supported_kick(original, values):
    """Shift the trunk and supporting hip together through single support."""
    q = original.copy()
    phase = np.linspace(0, 1, len(q))
    weight = smooth((phase - 0.15) / 0.22) * smooth((0.89 - phase) / 0.19)
    q[:, [14, 18, 20, 8, 19]] += weight[:, None] * np.asarray(values[:5])
    if len(values) == 7:
        # Extend the supporting knee while keeping the summed pitch unchanged.
        # Leg trials are mirrored to left strikes before applying this offset.
        q[:, [13, 16, 17]] += weight[:, None] * values[6] * np.array([1, -2, 1])
    idx = np.linspace(0, len(q) - 1, round(len(q) / values[5]))
    q = PchipInterpolator(np.arange(len(q)), q, axis=0)(idx)
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    return q


def compact_uppercut(base, values):
    roll, pitch, elbow, wrist, frames = values
    q = swing(base, kind="uppercut", frames=frames)
    t = np.linspace(0, 1, frames)
    q[:, [22, 23, 25, 27]] += curve(t, [0, 0.86, 1, 0.62, 0])[:, None] * np.array(
        [pitch, roll, elbow, wrist]
    )
    return q


def references(guard, *, revised=False):
    raw = clips()
    base = pack(raw["hold"])[0].copy()
    base[22:] = guard
    result = {}
    for i in range(8, 16):
        motion = ("step_forward", "step_back", "step_left", "step_right")[(i - 8) // 2]
        q = moving(pack(raw[motion]), DIRECTIONS[i][2])
        q[:, 22:] = guard
        result[COMMANDS[i]] = q
    kick = pack(raw["right_kick"])
    for name, params in LEGS.items():
        kind = name.split("_")[1]
        q = leg(kick, kind, params)
        fade = smooth(np.minimum(np.arange(len(q)), np.arange(len(q))[::-1]) / 12)
        q[:, 22:] = guard + fade[:, None] * (q[:, 22:] - guard)
        result[name] = reflect(q) if name.startswith("left") else q
    for name, params in HOOKS.items():
        q = swing(base, params[:-1], frames=params[-1])
        result[name] = reflect(q) if name.startswith("right") else q
    result["left_uppercut"] = swing(base, kind="uppercut")
    if revised:
        result["left_uppercut"] = compact_uppercut(base, (0.12, -0.04, -0.17, -0.2, 32))
        result["left_side_kick"] = supported_kick(
            result["left_side_kick"], (0.0796, -0.0772, 0.0465, -0.0421, 0.066, 1.0324)
        )
        result["right_hook"] = reflect(
            swing(base, REVISED_RIGHT_HOOK[:-1], frames=REVISED_RIGHT_HOOK[-1])
        )
    result["right_uppercut"] = reflect(result["left_uppercut"])
    result["left_body_hook"] = swing(base, kind="body")
    result["rush"] = rush(pack(raw["step_forward"]), result["left_hook"])
    q = np.tile(base, (60, 1))
    t = np.linspace(0, 1, len(q))
    q[:, 7 + 22] += curve(t, [0, 0.8, 0.68, 0.8, 0.66, 0])
    q[:, 7 + 23] += curve(t, [0, -0.31, -0.02, -0.31, -0.02, 0])
    q[:, 7 + 25] += curve(t, [0, 0.55, 0.16, 0.55, 0.16, 0])
    result["emote"] = q
    result["neutral"] = np.tile(base, (15, 1))
    return result


class Repertoire:
    def __init__(self, candidates=None, *, travel=False, revised=False):
        self.revised = revised
        self.travel = travel
        self.candidates = candidates or {}

    def install(self, a):
        tr = a.tracker
        device = tr.device
        motion = references(tr.initial_guard.cpu().numpy(), revised=self.revised)
        motion.update(self.candidates)
        self.names = (*NAMES, *(k for k in self.candidates if k not in NAMES))
        new = self.names[len(CLIPS) :]
        refs = [motion[name] for name in new]
        data = np.concatenate(refs)
        if not np.isfinite(data).all() or data.shape[1] != 36:
            raise ValueError("Invalid reference")
        self.lengths = [len(q) for q in refs]
        lengths = torch.tensor(self.lengths, device=device)
        tr.offset = torch.cat((tr.offset, len(tr.joints) + lengths.cumsum(0) - lengths))
        tr.length = torch.cat((tr.length, lengths))
        from .tracker import rotation

        q = a.q.new_tensor(data)
        tr.joints = torch.cat((tr.joints, q[:, 7:][:, tr.to_policy]))
        tr.pos = torch.cat((tr.pos, q[:, :3]))
        tr.rot = torch.cat((tr.rot, rotation(q[:, 3:7])))
        self.limb = torch.tensor(
            [LIMB.get(k.split("@")[0], 0) for k in self.names], device=device
        )
        self.window = torch.tensor(
            [
                (0.44, 0.79)
                if k.startswith("rush")
                else (0.24, 0.79)
                if 4 <= int(LIMB.get(k.split("@")[0], 0)) <= 6
                else (0.12, 0.81)
                for k in self.names
            ],
            device=device,
        )
        self.lens = tr.length.tolist()
        a.contact_role = torch.zeros_like(tr.skill)
        for side, sign in enumerate((1, -1)):
            for stem, code in (("left_foot", 5), ("left_shin", 8), ("right_shin", 7)):
                for i in range(a.model.ngeom):
                    if a.model.geom(i).name.startswith(f"g1_{side}/" + stem):
                        a.codes[i] = sign * code
        h = hashlib.sha256(str((VERSION, COMMANDS, PLANS, self.lens)).encode())
        for table in (tr.joints, tr.pos, tr.rot, self.limb, self.window):
            h.update(table.cpu().numpy().round(5).tobytes())
        if self.travel:
            h.update(TRAVEL.encode())
            self.guidance_enabled = torch.ones(2 * a.n, device=device, dtype=torch.bool)
            self.protected = torch.tensor([20, 27], device=device)
            self.profiles = torch.tensor(
                [
                    [name == "left_uppercut", name == "right_uppercut"]
                    for name in self.names
                ],
                device=device,
            )
            self.limits = a.bounds[self.protected].T.contiguous()
            self.reserve = a.q.new_tensor([0.38, 0.38])
            self.preview = a.q.new_tensor([0.04, 0.04])
            for t in (
                self.protected,
                self.profiles,
                self.limits,
                self.reserve,
                self.preview,
            ):
                h.update(t.cpu().numpy().tobytes())
        self.digest = h.hexdigest()

    def guide(self, a):
        # Restrict the position request as the joint approaches a stop.
        # Neither the measured pose nor the motor model is edited.
        j = self.protected
        q = a.q[:, 7:][:, j]
        travel = a.v[:, 6:][:, j] * self.preview
        lower, upper = self.limits.unbind()
        near_hi = (q + travel.clamp_min(0) - upper + self.reserve).clamp_min(0)
        near_lo = (lower + self.reserve - q - travel.clamp_max(0)).clamp_min(0)
        aim = a.targets[:, j]
        high = upper - self.reserve - 1.6 * near_hi
        low = lower + self.reserve + 1.6 * near_lo
        # Always permit a return toward the centre.
        guided = torch.clamp(aim, min=low.clamp_max(0), max=high.clamp_min(0))
        enabled = (
            self.profiles[a.tracker.skill] & (a.active & self.guidance_enabled)[:, None]
        )
        # Fade in corrections only in the last part of the predicted travel.
        w = ((near_hi + near_lo) / self.reserve).clamp(0, 1)
        a.targets[:, j] = torch.where(enabled, torch.lerp(aim, guided, w), aim)

    def contact(self, a):
        tr = a.tracker
        t = tr.frame / tr.length[tr.skill]
        lo, hi = self.window[tr.skill].unbind(1)
        a.contact_role.copy_(torch.where((t >= lo) & (t <= hi), self.limb[tr.skill], 0))


def arena(n, candidates=None, *, travel=False, revised=False):
    from .arena import Arena

    return Arena(
        n,
        punches=PUNCHES,
        range_step=True,
        boxing=True,
        fitted=True,
        repertoire=Repertoire(candidates, travel=travel, revised=revised),
    )


class Combat(Match):
    clean = True

    def __init__(self, a, round_ticks=600, enabled=None):
        super().__init__(a, round_ticks=round_ticks)
        library = a.repertoire
        self.names = library.names
        self.plans = torch.tensor(
            [
                [self.names.index(x) for x in seq] + [0] * (7 - len(seq))
                for seq in PLANS
            ],
            device=self.device,
        )
        self.queue = torch.zeros((2 * a.n, 6), device=self.device, dtype=torch.long)
        self.started = torch.zeros_like(self.ids)
        self.allowed = torch.tensor(
            [i in (range(33) if enabled is None else enabled) for i in range(33)],
            device=self.device,
        )
        features = []
        for i, name in enumerate(self.names):
            d = next(
                (DIRECTIONS[k] for k in range(2, 16) if name == PLANS[k][0]), (0, 0, 0)
            )
            limb = LIMB.get(name, 0)
            features.append([*d, int(limb == 2), int(limb == 3), int(limb >= 4)])
        self.features = a.q.new_tensor(features)

    def start(self, *args):
        super().start(*args)
        self.queue.zero_()
        self.started.zero_()

    def observe(self):
        obs, mask, _ = super().observe()
        gap = 2 * obs[:, 208]
        yaw = torch.atan2(obs[:, 207], obs[:, 206])
        bearing = yaw.abs()
        free = mask[:, 1] & (self.queue[:, 0] == 0)
        valid = free[:, None] & self.allowed[None, :]
        valid[:, 0] = True
        # A stride cannot be restarted mid-step. At range, keep the full set
        # of directions. In close quarters make space before combining a step and turn.
        front, left, back, right = (4 * obs[:, 202:206]).unbind(1)
        valid[:, 2] &= mask[:, 2] & (front > 0.55) & (bearing < 0.55)
        valid[:, 3] &= (back > 0.4) & ((gap < 0.5) | (gap > 1.3))
        valid[:, 4] &= (left > 0.32) & ((yaw > 0.09) | (gap > 1.2))
        valid[:, 5] &= (right > 0.32) & ((yaw < -0.09) | (gap > 1.2))
        valid[:, 6] &= (yaw > 0.14) | (gap > 1.3)
        valid[:, 7] &= (yaw < -0.14) | (gap > 1.3)
        valid[:, 8:10] &= ((gap > 0.82) & (front > 0.55))[:, None]
        valid[:, 10:12] &= ((back > 0.4) & ((gap < 0.43) | (gap > 1.3)))[:, None]
        valid[:, 12:14] &= ((left > 0.32) & ((yaw > 0.18) | (gap > 1.2)))[:, None]
        valid[:, 14:16] &= ((right > 0.32) & ((yaw < -0.18) | (gap > 1.2)))[:, None]
        valid[:, 16:19] &= ((gap >= 0.49) & (gap < 0.72) & (bearing < 0.28))[:, None]
        valid[:, 16:18] &= (gap < 0.65)[:, None]
        valid[:, 19] &= (gap < 0.45) & (bearing < 0.32)
        valid[:, 20:32] &= ((gap <= 0.72) & (bearing < 0.65))[:, None]
        valid[:, 27] = (
            free & self.allowed[27] & (gap > 0.74) & (gap < 1.12) & (bearing < 0.28)
        )
        valid[:, 32] &= gap > 1.10
        obs[:, 83] = free
        obs[:, 169] = free[self.a.sides]
        return obs, valid, None

    def advance(self, actions, mask):
        ok = mask.gather(1, actions[:, None]).squeeze(1)
        self.errors.logical_or_(~ok)
        new = (actions != 0) & ok
        follow = (self.queue[:, 0] != 0) & self.a.ready()
        seq = self.plans[actions]
        self.started.copy_(
            torch.where(new, seq[:, 0], torch.where(follow, self.queue[:, 0], 0))
        )
        self.queue.copy_(
            torch.where(
                new[:, None],
                seq[:, 1:],
                torch.where(follow[:, None], torch.roll(self.queue, -1, 1), self.queue),
            )
        )
        self.queue[:, -1].masked_fill_(follow, 0)
        self.execute(self.started, new | follow)
        self.assign_reward()
        self.queue.masked_fill_(self.terminal.bool()[:, None], 0)
        return new | follow

    def assign_reward(self):
        self.reward = match_reward(
            self.delta, self.a.lost, self.a.score[:, 0], self.a.done
        )


def impact_margin(scored, forward_impulse):
    """Bounded training credit for the first full scoring window of each strike."""
    earned = scored * (forward_impulse - 1.0).clamp(0, 5) * 0.015
    pairs = earned.view(-1, 2)
    return (pairs - pairs.flip(1)).flatten()


def admitted(report):
    if (
        report["schema"] != VERSION
        or report["hz"] != 500
        or set(report["groups"]) != set(COMMANDS)
    ):
        raise ValueError("Require the complete command screen")
    enabled = []
    for i, name in enumerate(COMMANDS):
        group = report["groups"][name]
        strikes = sum(k in LIMB for k in PLANS[i])
        if (
            group["id"] != i
            or group["n"] < 12
            or group["attempts"] != strikes * group["n"]
            or not 0 <= group["clean"] <= group["attempts"]
        ):
            raise ValueError(f"Invalid screen for {name}")
        if (
            group["accepted"]
            and group["passed"] == group["n"] == group["defender_pass"]
            and group["limit_rad"] < 0.02
            and group["speed_ratio"] <= 1
            and (not strikes or group["clean"])
        ):
            enabled.append(i)
    if not {0, 1, 2, 6, 7, 21, 24} <= set(enabled):
        raise ValueError("Missing basic commands")
    return enabled


def close_opening(n, seed):
    """Change one in four training starts. Preserve all motor delays and headings."""
    from .boxing import opening

    gap, delays, yaw = opening(n, seed)
    gap[::4] = np.random.default_rng(seed + 9106).uniform(0.335, 0.371, len(gap[::4]))
    return gap, delays, yaw


def checked_combat(n, *, revised=False, trial=None, expected_digest=None):
    import json

    from . import STORE
    from .boxing import DATA

    path = STORE / ("combat_revised.json" if revised else "combat_check.json")
    report = json.loads((path if path.exists() else DATA / path.name).read_text())
    candidates = None
    if trial is not None:
        from .skill_search import validated_motion

        if not revised:
            raise ValueError("Skill trials need the revised base")
        candidates, report = validated_motion(
            trial, report, expected_digest=expected_digest
        )
    enabled = admitted(report)
    a = arena(n, candidates=candidates, revised=revised)
    if (
        a.repertoire.digest != report["motion_sha256"]
        or a.punch_hashes != report["adapters"]
    ):
        raise ValueError("Revalidate the exact motions and adapters before using them")
    return a, enabled
