from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional, Protocol

import numpy as np

from maker_l01_controller.framework.inference import InferenceFrame, PolicyOutput
from maker_l01_controller.framework.mod_api import ResourceHandle, RobotControlState
from maker_l01_controller.framework.mod_api import StateBehavior
from maker_l01_controller.framework.mod_api import (
    JointCommandComposer, JointCommandLayer, JointLayout, JointTargetBuffer,
)
from maker_l01_controller.framework.mod_api.transition import (
    EntryFrameProvider,
    MotorFrame,
    RunningFrameProvider,
)

from .head_control import HeadReference


HEAD_JOINT_NAMES = ("head_y_joint", "head_z_joint")
GIGA_WBC_HEAD_JOINTS = JointLayout(HEAD_JOINT_NAMES, label="GIGA_WBC PICO head")

if TYPE_CHECKING:
    from maker_l01_controller.framework.mod_api import LoggerLike, RobotControlContext


class GigaWbcPolicy(Protocol):
    output: PolicyOutput
    last_status: str
    head_reference: HeadReference

    def bind_logger(self, logger: LoggerLike) -> None:
        ...

    def reset(self, frame: InferenceFrame | None = None) -> None:
        ...

    def step(
        self,
        frame: InferenceFrame,
        dt: float,
        *,
        advance: bool = True,
    ) -> PolicyOutput:
        ...

    def configure_runtime(
        self,
        *,
        yaw_bias_rad: float,
        live_ref_timeout_s: float,
        idle_frame_start: int,
        source_blend_duration_s: float,
    ) -> None:
        ...

    def has_fresh_live_reference(self, timeout_s: float | None = None) -> bool:
        ...

    def reset_yaw_alignment(self) -> None:
        ...


class GigaWbcTeleopState(
    RobotControlState,
    EntryFrameProvider,
    RunningFrameProvider,
):
    """Compose model body joints with a bounded PICO head reference."""

    def __init__(
        self,
        name: str,
        state_id: int,
        policy: ResourceHandle[GigaWbcPolicy],
        *,
        require_live_reference: bool = False,
        yaw_bias_rad: float = 0.0,
        live_reference_timeout_s: float = 0.5,
        live_reference_stable_seconds: float = 0.0,
        idle_frame_start: int = 3509,
        source_blend_seconds: float = 0.4,
        head_control_enabled: bool = True,
        head_pitch_limit_rad: float = 0.5,
        head_yaw_limit_rad: float = 1.0,
        head_pitch_speed_rad_s: float = 1.5,
        head_yaw_speed_rad_s: float = 2.0,
        head_deadband_rad: float = 0.015,
    ) -> None:
        super().__init__(name, state_id, resources=(policy,))
        self._policy = policy
        self.require_live_reference = bool(require_live_reference)
        self.yaw_bias_rad = float(yaw_bias_rad)
        self.live_reference_timeout_s = float(live_reference_timeout_s)
        self.live_reference_stable_seconds = float(live_reference_stable_seconds)
        self.idle_frame_start = int(idle_frame_start)
        self.source_blend_seconds = float(source_blend_seconds)
        self.head_control_enabled = bool(head_control_enabled)
        self.head_pitch_limit_rad = float(head_pitch_limit_rad)
        self.head_yaw_limit_rad = float(head_yaw_limit_rad)
        self.head_pitch_speed_rad_s = float(head_pitch_speed_rad_s)
        self.head_yaw_speed_rad_s = float(head_yaw_speed_rad_s)
        self.head_deadband_rad = float(head_deadband_rad)
        self._validate_config()
        self._last_running_frame: Optional[MotorFrame] = None
        self._entry_hold_frame: Optional[MotorFrame] = None
        self._entry_blend_target: Optional[MotorFrame] = None
        self._entry_blend_output: Optional[MotorFrame] = None
        self._entry_blend_elapsed = 0.0
        self._live_reference_stable_elapsed = 0.0
        self._policy_preroll_started = False
        self._live_takeover_started = False
        self._policy_logger_bound = False
        self._reference_wait_logged = False
        self._head_command = JointTargetBuffer(GIGA_WBC_HEAD_JOINTS)
        self._command_composer: JointCommandComposer | None = None
        self._head_tracking_active: bool | None = None

    @property
    def policy(self) -> GigaWbcPolicy:
        return self._policy.get()

    def _validate_config(self) -> None:
        finite_values = (
            self.yaw_bias_rad,
            self.live_reference_timeout_s,
            self.live_reference_stable_seconds,
            self.source_blend_seconds,
            self.head_pitch_limit_rad,
            self.head_yaw_limit_rad,
            self.head_pitch_speed_rad_s,
            self.head_yaw_speed_rad_s,
            self.head_deadband_rad,
        )
        if not all(math.isfinite(value) for value in finite_values):
            raise ValueError("GIGA_WBC numeric parameters must be finite")
        if self.live_reference_timeout_s <= 0.0:
            raise ValueError("live_reference_timeout_s must be positive")
        if self.live_reference_stable_seconds < 0.0:
            raise ValueError("live_reference_stable_seconds must be non-negative")
        if self.idle_frame_start < 0:
            raise ValueError("idle_frame_start must be non-negative")
        if self.source_blend_seconds < 0.0:
            raise ValueError("source_blend_seconds must be non-negative")
        if min(self.head_pitch_limit_rad, self.head_yaw_limit_rad,
               self.head_pitch_speed_rad_s, self.head_yaw_speed_rad_s) <= 0.0:
            raise ValueError("head limits and speeds must be positive")
        if self.head_deadband_rad < 0.0:
            raise ValueError("head_deadband_rad must be non-negative")

    def on_prepare(
        self,
        ctx: RobotControlContext,
        from_state: StateBehavior[RobotControlContext],
    ) -> None:
        if not self._policy_logger_bound:
            self.policy.bind_logger(self.logger)
            self._policy_logger_bound = True
        self.policy.configure_runtime(
            yaw_bias_rad=self.yaw_bias_rad,
            live_ref_timeout_s=self.live_reference_timeout_s,
            idle_frame_start=self.idle_frame_start,
            source_blend_duration_s=self.source_blend_seconds,
        )
        self.policy.reset(ctx.inference_frame)
        self._last_running_frame = None
        last = ctx.last_motor_frame
        self._entry_hold_frame = MotorFrame.create(
            last.layout,
            last.qpos,
            last.kp,
            last.kd,
            vel=last.vel,
            torque=last.torque,
        )
        self._entry_blend_target = MotorFrame.empty(ctx.robot_layout)
        self._entry_blend_output = MotorFrame.empty(ctx.robot_layout)
        self._entry_blend_elapsed = 0.0
        self._live_reference_stable_elapsed = 0.0
        self._policy_preroll_started = False
        self._live_takeover_started = False
        self._reference_wait_logged = False
        self._command_composer = None
        self._head_tracking_active = None
        if self.head_control_enabled:
            indices = [last.layout.index(name) for name in HEAD_JOINT_NAMES]
            initial = last.qpos[indices]
            if not np.isfinite(initial).all():
                raise ValueError("GIGA_WBC entry head position must be finite")
            # Start at the previous command, not zero, to avoid an entry jump.
            np.copyto(self._head_command.position, initial)
            self._head_command.kp.fill(16.747)
            self._head_command.kd.fill(1.066)
            body = self.policy.output.joints
            self._command_composer = JointCommandComposer(
                JointLayout((*body.layout.names, *HEAD_JOINT_NAMES), label="GIGA_WBC body+head"),
                (JointCommandLayer("body", body),
                 JointCommandLayer("pico_head", self._head_command.view)),
            )

    def _update_head_command(self, desired: np.ndarray | None, dt: float) -> None:
        if not self.head_control_enabled or desired is None:
            return
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError("head control dt must be finite and non-negative")
        target = np.asarray(desired, dtype=np.float32)
        if target.shape != (2,) or not np.isfinite(target).all():
            return
        target = np.clip(target, (-self.head_pitch_limit_rad, -self.head_yaw_limit_rad),
                         (self.head_pitch_limit_rad, self.head_yaw_limit_rad))
        target[np.abs(target) < self.head_deadband_rad] = 0.0
        # A scheduler stall must not permit one large catch-up motion.
        step = np.asarray((self.head_pitch_speed_rad_s, self.head_yaw_speed_rad_s)) * min(dt, 0.05)
        self._head_command.position += np.clip(target - self._head_command.position, -step, step)

    def get_entry_frame(self, ctx: RobotControlContext) -> MotorFrame:
        return self._entry_hold_frame or self._motor_frame_from_target(
            ctx,
            self.policy.output.joints,
        )

    def sample_running_frame(
        self,
        ctx: RobotControlContext,
        dt: float,
        *,
        advance: bool,
    ) -> MotorFrame:
        if not advance:
            return self._last_running_frame or self.get_entry_frame(ctx)
        hold = self._entry_hold_frame
        output: PolicyOutput | None = None
        if not self._live_takeover_started:
            live_reference_fresh = (
                self.policy.has_fresh_live_reference(self.live_reference_timeout_s)
                if self.require_live_reference
                else True
            )
            if self.require_live_reference and live_reference_fresh:
                self._live_reference_stable_elapsed += min(max(dt, 0.0), 0.05)
                if not self._policy_preroll_started:
                    self._policy_preroll_started = True
                    self.logger.info(
                        "Live GIGA_WBC reference received; prerunning the policy "
                        "until the reference is stable while motors retain normal output"
                    )
            elif self.require_live_reference:
                self._live_reference_stable_elapsed = 0.0

            if self._policy_preroll_started:
                # Build the causal model history before any policy command reaches
                # the motors. This also absorbs the first-inference latency while
                # the robot is still holding the previous normal command.
                output = self.policy.step(ctx.inference_frame, dt, advance=True)

            ready = not self.require_live_reference or (
                live_reference_fresh
                and self._live_reference_stable_elapsed
                >= self.live_reference_stable_seconds
            )
            if not ready:
                if not self._reference_wait_logged:
                    self.logger.info(
                        "Waiting for a stable GIGA_WBC live reference; retaining "
                        "the pre-entry normal output"
                    )
                    self._reference_wait_logged = True
                if hold is None:
                    raise RuntimeError("GIGA_WBC entry hold frame is not initialized")
                return hold
            self._live_takeover_started = True
            self._entry_blend_elapsed = 0.0
            self._reference_wait_logged = False
            self.logger.info("GIGA_WBC live reference is stable; starting smooth takeover")

        if output is None:
            output = self.policy.step(ctx.inference_frame, dt, advance=True)
        frame = self._motor_frame_from_target(ctx, output.joints)
        if self.head_control_enabled:
            live_reference_fresh = self.policy.has_fresh_live_reference(
                self.live_reference_timeout_s
            )
            desired = (
                self.policy.head_reference.target(self.live_reference_timeout_s)
                if live_reference_fresh
                else None
            )
            active = desired is not None
            if active != self._head_tracking_active:
                self.logger.info(
                    "GIGA_WBC PICO head reference is ready; tracking with rate limits"
                    if active
                    else (
                        "GIGA_WBC PICO head reference is unavailable or stale; "
                        "holding the previous target"
                    )
                )
                self._head_tracking_active = active
            self._update_head_command(desired, dt)
            if self._command_composer is None:
                raise RuntimeError("GIGA_WBC head composer is not prepared")
            frame = self._command_composer.compose()
        if (
            hold is not None
            and self._entry_blend_elapsed < self.source_blend_seconds
        ):
            target = self._entry_blend_target
            blended = self._entry_blend_output
            if target is None or blended is None:
                raise RuntimeError("GIGA_WBC entry transition buffer is not initialized")
            ctx.resolve_motor_frame(frame, target)
            self._entry_blend_elapsed += dt
            progress = min(
                self._entry_blend_elapsed / max(self.source_blend_seconds, 1.0e-6),
                1.0,
            )
            alpha = progress**3 * (progress * (progress * 6.0 - 15.0) + 10.0)
            for source, destination, result in (
                (hold.qpos, target.qpos, blended.qpos),
                (hold.kp, target.kp, blended.kp),
                (hold.kd, target.kd, blended.kd),
                (hold.vel, target.vel, blended.vel),
                (hold.torque, target.torque, blended.torque),
            ):
                np.subtract(destination, source, out=result)
                result *= alpha
                result += source
            frame = blended
        if self.head_control_enabled:
            # Body entry blending must not accelerate the separately rate-limited head.
            indices = [frame.layout.index(name) for name in HEAD_JOINT_NAMES]
            frame.qpos[indices] = self._head_command.position
        self._last_running_frame = frame
        return frame

    def on_enter(self, ctx: RobotControlContext) -> None:
        self.logger.info(
            "GIGA_WBC teleoperation is active; hold A+B+X+Y on PICO to request "
            "calibration, then press A+X to enable live pose control"
        )
        if not self.require_live_reference:
            self.logger.info(
                "GIGA_WBC fixed standing reference is active; closed-loop control "
                "continues while waiting for PICO calibration"
            )
        status = "enabled" if self.head_control_enabled else "disabled"
        self.logger.info(f"GIGA_WBC PICO head tracking: {status}")

    def on_update(self, ctx: RobotControlContext, dt: float) -> None:
        self._apply_frame(ctx, self.sample_running_frame(ctx, dt, advance=True))

    def on_action(self, ctx: RobotControlContext, action_name: str) -> bool:
        if action_name != "reset_alignment":
            return False
        self.policy.reset_yaw_alignment()
        return True

__all__ = ["GigaWbcTeleopState"]
