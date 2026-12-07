from maker_l01_controller.framework.mod_api import (
    ModDefinition,
    ModLoadContext,
    ResourceKey,
    ResourceLoadContext,
)
from maker_l01_controller.policies import (
    HumanoidGaitPolicyLiteIsaaclab,
)

from .normal_state import NormalState
from .pd_brake_state import PdBrakeState
from .zero_torque_state import ZeroTorqueState


NORMAL_POLICY = ResourceKey[HumanoidGaitPolicyLiteIsaaclab](
    "com.maker.basic_actions/normal_policy"
)
def _load_normal_policy(context: ResourceLoadContext) -> HumanoidGaitPolicyLiteIsaaclab:
    return HumanoidGaitPolicyLiteIsaaclab(str(context.asset("assets/amp_terrain.onnx")))


def create_mod(context: ModLoadContext) -> ModDefinition:
    context.register_resource(NORMAL_POLICY, _load_normal_policy)

    normal_policy = context.resource(NORMAL_POLICY)

    return ModDefinition(
        state_factories={
            "normal": lambda state: NormalState(
                state.name,
                state.state_id,
                normal_policy,
            ),
            "zero_torque": lambda state: ZeroTorqueState(
                state.name,
                state.state_id,
            ),
            "pd_brake": lambda state: PdBrakeState(
                state.name,
                state.state_id,
                normal_policy,
            ),
        }
    )


__all__ = ["NORMAL_POLICY", "create_mod"]
