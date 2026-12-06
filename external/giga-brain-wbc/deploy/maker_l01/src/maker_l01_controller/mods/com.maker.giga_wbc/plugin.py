from maker_l01_controller.framework.mod_api import (
    ModDefinition,
    ModLoadContext,
    ResourceKey,
    ResourceLoadContext,
    StateBuildContext,
)

from .policy import GigaWbcMakerL01Policy
from .state import GigaWbcPolicy, GigaWbcTeleopState


GIGA_WBC_POLICY = ResourceKey[GigaWbcPolicy]("com.maker.giga_wbc/policy")


def _load_policy(context: ResourceLoadContext) -> GigaWbcPolicy:
    return GigaWbcMakerL01Policy(
        str(context.asset("assets/policy_encoder.onnx")),
        str(context.asset("assets/policy_decoder.onnx")),
        use_smpl_ref_zmq=True,
    )


def _build_state(state: StateBuildContext, policy) -> GigaWbcTeleopState:
    return GigaWbcTeleopState(
        state.name,
        state.state_id,
        policy,
        require_live_reference=state.bool_param("require_live_reference", False),
        yaw_bias_rad=state.float_param("yaw_bias_rad", 0.0),
        live_reference_timeout_s=state.float_param("live_reference_timeout_s", 0.5),
        live_reference_stable_seconds=state.float_param(
            "live_reference_stable_seconds", 0.0
        ),
        idle_frame_start=state.int_param("idle_frame_start", 0),
        source_blend_seconds=state.float_param("source_blend_seconds", 0.4),
        head_control_enabled=state.bool_param("head_control_enabled", True),
        head_pitch_limit_rad=state.float_param("head_pitch_limit_rad", 0.5),
        head_yaw_limit_rad=state.float_param("head_yaw_limit_rad", 1.0),
        head_pitch_speed_rad_s=state.float_param("head_pitch_speed_rad_s", 1.5),
        head_yaw_speed_rad_s=state.float_param("head_yaw_speed_rad_s", 2.0),
        head_deadband_rad=state.float_param("head_deadband_rad", 0.015),
    )


def create_mod(context: ModLoadContext) -> ModDefinition:
    context.register_resource(GIGA_WBC_POLICY, _load_policy, policy="startup")
    policy = context.resource(GIGA_WBC_POLICY)
    return ModDefinition(
        state_factories={
            "giga_wbc_teleop": lambda state: _build_state(state, policy),
        }
    )


__all__ = ["GIGA_WBC_POLICY", "create_mod"]
