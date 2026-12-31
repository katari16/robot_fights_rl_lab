"""Compile the framework's fixed set of transition types."""

from collections.abc import Mapping

from maker_l01_controller.framework.mod_api.transition import TransitionPlan


def compile_transition(name: str, raw: Mapping[str, object]) -> TransitionPlan:
    # Import lazily because SequenceTransition recursively compiles its steps.
    from maker_l01_controller.framework.transitions import BUILTIN_TRANSITION_PLUGINS

    type_name = raw.get("type")
    if not isinstance(type_name, str) or not type_name:
        raise ValueError(f"transition profile '{name}' must define string field 'type'")
    plugin = BUILTIN_TRANSITION_PLUGINS.get(type_name)
    if plugin is None:
        available = ", ".join(sorted(BUILTIN_TRANSITION_PLUGINS))
        raise ValueError(
            f"unknown transition type '{type_name}' in profile '{name}'; "
            f"available: {available}"
        )
    return plugin.compile(name, raw)


__all__ = ["compile_transition"]
