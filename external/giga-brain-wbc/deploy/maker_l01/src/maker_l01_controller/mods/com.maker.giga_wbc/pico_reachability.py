"""Make extreme PICO crouches feasible without moving the foot targets.

This operates only on GMR reference IK tasks/limits, never policy actions or
hardware limits. It is inactive unless enabled in the PICO mapping JSON.
"""
from __future__ import annotations

import numpy as np


class PicoReachability:
    def __init__(self, engine, settings):
        self.engine = engine
        self.settings = dict(settings)
        self.start = float(settings.get('crouch_start_deg', 100.))
        self.full = float(settings.get('crouch_full_deg', 135.))
        self.body_scale = float(settings.get('crouch_body_position_scale', .1))
        self.leg_scale = float(settings.get('crouch_leg_orientation_scale', .1))
        self.foot_scale = float(settings.get('foot_position_weight_scale', 1.))
        self.knee_max = float(settings.get('knee_reference_max_deg', 140.))
        values = [self.start, self.full, self.body_scale, self.leg_scale, self.foot_scale, self.knee_max]
        if not np.isfinite(values).all() or not (0 <= self.start < self.full < 180):
            raise ValueError('Invalid PICO reachability thresholds')
        if not (0 < self.body_scale <= 1 and 0 < self.leg_scale <= 1 and self.foot_scale >= 1):
            raise ValueError('Invalid PICO reachability task scales')
        import mink

        limit = mink.ConfigurationLimit(engine.model)
        for name in ('l_knee_y_joint', 'r_knee_y_joint'):
            joint = engine.model.joint(name)
            cap = np.deg2rad(self.knee_max)
            if not joint.range[0] < cap <= joint.range[1]:
                raise ValueError('PICO knee reference limit must stay inside robot joint range')
            limit.upper[int(joint.qposadr[0])] = cap
        # Replace the position constraint with the same physical ranges plus
        # stricter knees. Keep velocity/other limits without duplicating rows
        # in every QP. The MJCF/hardware ranges themselves are not modified.
        engine.ik_limits = [item for item in engine.ik_limits if not isinstance(item, mink.ConfigurationLimit)] + [limit]
        self.tasks = []
        for stage in (1, 2):
            table = getattr(engine, 'ik_match_table' + str(stage))
            tasks = getattr(engine, 'human_body_to_task' + str(stage))
            for human, position, orientation, _, _ in table.values():
                if human in tasks:
                    self.tasks.append((human, tasks[human], position, orientation))
        self.crouch_amount = 0.

    @staticmethod
    def knee_angle(frame, side):
        thigh = np.asarray(frame[side + '_Knee'][0]) - frame[side + '_Hip'][0]
        shin = np.asarray(frame[side + '_Ankle'][0]) - frame[side + '_Knee'][0]
        denominator = np.linalg.norm(thigh) * np.linalg.norm(shin)
        if not np.isfinite(denominator) or denominator < 1e-8:
            raise ValueError('Invalid PICO leg geometry')
        return float(np.rad2deg(np.arccos(np.clip(np.dot(thigh, shin) / denominator, -1., 1.))))

    def update(self, frame):
        # A high swing knee alone is not a bilateral crouch. No history/filter,
        # contact inference, root rescaling, or foot locking is introduced here.
        bend = min(self.knee_angle(frame, 'Left'), self.knee_angle(frame, 'Right'))
        amount = np.clip((bend - self.start) / (self.full - self.start), 0., 1.)
        self.crouch_amount = float(amount * amount * (3. - 2. * amount))
        position_scale = 1. - self.crouch_amount * (1. - self.body_scale)
        orientation_scale = 1. - self.crouch_amount * (1. - self.leg_scale)
        for name, task, position, orientation in self.tasks:
            foot = name in ('Left_Foot', 'Right_Foot')
            leg = name in ('Left_Hip', 'Right_Hip', 'Left_Knee', 'Right_Knee')
            # In deep crouches, let body height and leg pose yield to the feet
            # and joint constraints. Keep pelvis/torso/foot orientation costs.
            task.set_position_cost(position * (self.foot_scale if foot else position_scale))
            task.set_orientation_cost(orientation * (orientation_scale if leg else 1.))
