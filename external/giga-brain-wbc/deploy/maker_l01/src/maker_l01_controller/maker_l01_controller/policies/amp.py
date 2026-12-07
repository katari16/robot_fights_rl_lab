"""The original 960D AMP normal policy for the L01 body joints."""

import numpy as np

from maker_l01_controller.framework.inference.api import InferenceFrame, PolicyOutput
from maker_l01_controller.framework.inference.contract import PolicyJointContract
from maker_l01_controller.framework.inference.history import HistoryBuffer
from maker_l01_controller.framework.inference.model import ModelSpec
from maker_l01_controller.framework.inference.policy import JointPolicy
from maker_l01_controller.framework.inference.runtime import InferenceRuntime, default_runtime
from maker_l01_controller.framework.joints import JointTargetView
from maker_l01_controller.framework.mod_api.geometry import get_gravity_orientation

from .joints import ISAAC_PARAMETERS


class HumanoidGaitPolicyLiteIsaaclab(JointPolicy):
    """Port of the original example_demo normal policy's 960D model path."""

    joint_contract = PolicyJointContract(
        observation=ISAAC_PARAMETERS.layout,
        action=ISAAC_PARAMETERS.layout,
    )

    def __init__(
        self,
        model: str | ModelSpec,
        *,
        runtime: InferenceRuntime | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self._runtime = runtime or default_runtime()
        spec = model if isinstance(model, ModelSpec) else ModelSpec.portable_onnx(
            model, input_names=("obs",), output_names=("actions",)
        )
        self._backend = self._runtime.open_backend(spec, backend=backend)
        if tuple(self._backend.input_shape("obs")) != (1, 960):
            raise ValueError("AMP normal requires a 960D observation model")
        if tuple(self._backend.output_shape("actions")) != (1, 32):
            raise ValueError("AMP normal requires 29 actions and 3 estimated velocities")

        self._parameters = ISAAC_PARAMETERS
        self._input = np.zeros((1, 960), dtype=np.float32)
        self._inputs = {"obs": self._input}
        self._obs = self._input[0]
        self._single_obs = np.zeros(96, dtype=np.float32)
        self._history = HistoryBuffer(10, (96,), dtype=np.float32)
        self._command = np.zeros(3, dtype=np.float32)
        self._previous_action = np.zeros(29, dtype=np.float32)
        self._previous_action_checkpoint = np.empty_like(self._previous_action)
        self._scaled_action = np.empty_like(self._previous_action)
        self._estimated_velocity = np.zeros(3, dtype=np.float32)
        self._target = self._target_buffer.position
        np.copyto(self._target, self._parameters.default_position)
        self.default_target = JointTargetView(
            self.joint_contract.action,
            self._parameters.default_position,
            self._parameters.kp,
            self._parameters.kd,
        )
        self.publish_output(
            self._target, self._parameters.kp, self._parameters.kd,
            estimated_velocity=self._estimated_velocity,
        )
        self._fill_history(
            self._parameters.default_position,
            np.zeros(29, dtype=np.float32),
            np.array([1.0, 0.0, 0.0, 0.0]),
            np.zeros(3),
            self._command,
        )

    def reset(self, frame: InferenceFrame) -> None:
        joints = self.bind_joints(frame)
        if frame.command is None:
            raise ValueError("AMP normal requires frame.command")
        self._previous_action.fill(0.0)
        self._estimated_velocity.fill(0.0)
        np.copyto(self._target, self._parameters.default_position)
        self._fill_history(
            joints.position,
            joints.velocity,
            frame.quat_wxyz,
            frame.angular_velocity,
            frame.command,
        )
        self.publish_output(
            self._target, self._parameters.kp, self._parameters.kd,
            estimated_velocity=self._estimated_velocity,
        )

    def step(
        self,
        frame: InferenceFrame,
        dt: float,
        *,
        advance: bool = True,
    ) -> PolicyOutput:
        del dt  # The 960D model has no gait-phase observation.
        joints = self.bind_joints(frame)
        if frame.command is None:
            raise ValueError("AMP normal requires frame.command")
        if not advance:
            np.copyto(self._previous_action_checkpoint, self._previous_action)
        single_obs = self._build_single_observation(
            joints.position, joints.velocity, frame.quat_wxyz,
            frame.angular_velocity, frame.command,
        )
        if advance:
            self._history.append(single_obs)
            self._history.write_into(self._obs)
        else:
            self._history.preview_append_into(single_obs, self._obs)

        actions = np.asarray(self._backend.run(self._inputs)["actions"]).reshape(-1)
        np.copyto(self._previous_action, actions[:29])
        np.copyto(self._estimated_velocity, actions[29:32])
        np.multiply(self._previous_action, self._parameters.action_scale,
                    out=self._scaled_action)
        np.add(self._parameters.default_position, self._scaled_action,
               out=self._target)
        if not advance:
            np.copyto(self._previous_action, self._previous_action_checkpoint)
        return self.output

    def _fill_history(self, q, dq, quat, omega, command) -> None:
        self._history.fill(self._build_single_observation(q, dq, quat, omega, command))
        self._history.write_into(self._obs)

    def _build_single_observation(self, q, dq, quat, omega, command):
        obs = self._single_obs
        obs.fill(0.0)
        obs[0:3] = omega
        obs[3:6] = get_gravity_orientation(quat)
        np.copyto(self._command, command, casting="unsafe")
        obs[6:9] = self._command
        np.subtract(q, self._parameters.default_position, out=obs[9:38])
        obs[38:67] = dq
        obs[67:96] = self._previous_action
        return obs

    def close(self) -> None:
        self._backend.close()


__all__ = ["HumanoidGaitPolicyLiteIsaaclab"]
