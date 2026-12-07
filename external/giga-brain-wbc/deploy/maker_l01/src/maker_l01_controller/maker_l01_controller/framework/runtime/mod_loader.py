"""Project-specific Mod discovery and state-machine composition."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
import re
from types import ModuleType
import sys
from typing import cast

import yaml

from maker_l01_controller.framework.mod_api import ModDefinition, ModLoadContext, StateFactory
from maker_l01_controller.framework.mod_api_version import version_matches
from maker_l01_controller.framework.runtime.resource_manager import ResourceManager


ConfigMap = dict[str, object]
_MOD_FIELDS = {
    "id", "version", "enable", "requires", "runtime_requirements", "events",
    "states", "params", "speed_profiles", "routes", "actions",
}


@dataclass(frozen=True)
class _Requirement:
    id: str
    version: str | None = None


@dataclass(frozen=True)
class _DiscoveredMod:
    id: str
    version: str
    enabled: bool
    root: Path
    manifest_path: Path
    manifest: Mapping[str, object]
    requires: tuple[_Requirement, ...]


@dataclass(frozen=True)
class LoadedMod:
    id: str
    version: str
    root: Path
    manifest_path: Path
    requires: tuple[str, ...]
    status: str
    error: str | None = None
    warnings: tuple[str, ...] = ()


@dataclass
class ModRuntime:
    config: ConfigMap
    state_factories: dict[str, StateFactory]
    resources: ResourceManager
    mods: tuple[LoadedMod, ...]
    disabled_mods: tuple[LoadedMod, ...]
    unavailable_mods: tuple[LoadedMod, ...]
    _module_prefixes: tuple[str, ...] = field(repr=False)

    def close(self) -> None:
        try:
            self.resources.close()
        finally:
            _remove_modules(self._module_prefixes)


def load_mod_runtime(
    base_config: Mapping[str, object],
    *,
    built_in_root: Path,
    resource_cpu_affinity: frozenset[int] | None = None,
) -> ModRuntime:
    """Discover, validate and load every usable Mod."""
    sys.dont_write_bytecode = True
    discovered = _discover_mods((built_in_root,))
    enabled = {key: mod for key, mod in discovered.items() if mod.enabled}
    disabled = {key: mod for key, mod in discovered.items() if not mod.enabled}
    if not enabled:
        raise ValueError("no enabled Mods found")
    for mod in enabled.values():
        for requirement in mod.requires:
            if requirement.id in disabled:
                raise ValueError(f"Mod '{mod.id}' requires disabled Mod '{requirement.id}'")

    unavailable = {
        mod.id: error
        for mod in enabled.values()
        if (error := _requirements_error(mod)) is not None
    }
    changed = True
    while changed:
        changed = False
        for mod in enabled.values():
            if mod.id in unavailable:
                continue
            failed = next((item.id for item in mod.requires if item.id in unavailable), None)
            if failed is not None:
                unavailable[mod.id] = f"required Mod '{failed}' is unavailable: {unavailable[failed]}"
                changed = True

    candidates = {key: mod for key, mod in enabled.items() if key not in unavailable}
    ordered = _dependency_order(candidates)
    resources = ResourceManager(resource_cpu_affinity)
    definitions: dict[str, ModDefinition] = {}
    modules: list[ModuleType] = []
    try:
        for mod in ordered:
            definition, package = _load_definition(mod, resources)
            definitions[mod.id] = definition
            modules.append(package)
        resources.load_startup()
        config, factories = _compose_config(base_config, ordered, definitions)
    except BaseException:
        resources.close()
        prefixes = tuple(module.__name__ for module in modules)
        _remove_modules(prefixes)
        raise

    return ModRuntime(
        config=config,
        state_factories=factories,
        resources=resources,
        mods=tuple(_loaded(mod, "loaded") for mod in ordered),
        disabled_mods=tuple(_loaded(mod, "disabled") for mod in disabled.values()),
        unavailable_mods=tuple(
            _loaded(enabled[mod_id], "unavailable", reason)
            for mod_id, reason in unavailable.items()
        ),
        _module_prefixes=tuple(module.__name__ for module in modules),
    )


def _discover_mods(roots: Sequence[Path]) -> dict[str, _DiscoveredMod]:
    result: dict[str, _DiscoveredMod] = {}
    searched: list[str] = []
    for raw_root in roots:
        root = raw_root.expanduser().resolve()
        searched.append(str(root))
        if not root.is_dir():
            continue
        manifests = sorted(root.glob("*/mod.yaml"))
        if (root / "mod.yaml").is_file():
            manifests.insert(0, root / "mod.yaml")
        for path in manifests:
            raw = _mapping(_read_yaml(path), str(path))
            unknown = set(raw) - _MOD_FIELDS
            if unknown:
                raise ValueError(f"{path}: unknown fields: {sorted(unknown)}")
            mod_id = _required_string(raw, "id", path)
            if not re.fullmatch(r"[a-z0-9]+(?:[._-][a-z0-9]+)+", mod_id):
                raise ValueError(f"{path}: invalid Mod id '{mod_id}'")
            if mod_id in result:
                raise ValueError(
                    f"duplicate Mod id '{mod_id}': {result[mod_id].manifest_path}, {path}"
                )
            version = _required_string(raw, "version", path)
            enabled = raw.get("enable", True)
            if not isinstance(enabled, bool):
                raise ValueError(f"{path}: enable must be a boolean")
            result[mod_id] = _DiscoveredMod(
                mod_id,
                version,
                enabled,
                path.parent.resolve(),
                path.resolve(),
                raw,
                _read_requirements(raw.get("requires", ()), path),
            )
    if not result:
        raise ValueError(f"no Mods found in: {', '.join(searched)}")
    return result


def _dependency_order(mods: Mapping[str, _DiscoveredMod]) -> list[_DiscoveredMod]:
    ordered: list[_DiscoveredMod] = []
    visiting: list[str] = []
    visited: set[str] = set()

    def visit(mod_id: str) -> None:
        if mod_id in visited:
            return
        if mod_id in visiting:
            raise ValueError(f"Mod dependency cycle: {' -> '.join((*visiting, mod_id))}")
        mod = mods.get(mod_id)
        if mod is None:
            parent = visiting[-1] if visiting else "<root>"
            raise ValueError(f"Mod '{parent}' requires missing Mod '{mod_id}'")
        visiting.append(mod_id)
        for requirement in mod.requires:
            dependency = mods.get(requirement.id)
            if dependency is None:
                raise ValueError(f"Mod '{mod.id}' requires missing Mod '{requirement.id}'")
            if requirement.version and not version_matches(dependency.version, requirement.version):
                raise ValueError(
                    f"Mod '{mod.id}' requires '{requirement.id}' {requirement.version}, "
                    f"found {dependency.version}"
                )
            visit(requirement.id)
        visiting.pop()
        visited.add(mod_id)
        ordered.append(mod)

    for mod_id in sorted(mods):
        visit(mod_id)
    return ordered


def _requirements_error(mod: _DiscoveredMod) -> str | None:
    raw = _mapping(mod.manifest.get("runtime_requirements"), f"{mod.id}.runtime_requirements")
    unknown = set(raw) - {"python", "ros", "system"}
    if unknown:
        return f"unknown runtime requirement groups: {sorted(unknown)}"
    errors: list[str] = []
    for item in _sequence(raw.get("python"), "python requirements"):
        requirement = _mapping(item, "python requirement")
        name = requirement.get("import")
        if not isinstance(name, str) or not name:
            errors.append("python requirement needs import")
        elif importlib.util.find_spec(name) is None:
            errors.append(f"missing Python module '{name}'")
    for item in _sequence(raw.get("ros"), "ROS requirements"):
        requirement = _mapping(item, "ROS requirement")
        name = requirement.get("package")
        if not isinstance(name, str) or not name:
            errors.append("ROS requirement needs package")
            continue
        try:
            from ament_index_python.packages import get_package_prefix
            get_package_prefix(name)
        except Exception:
            errors.append(f"missing ROS package '{name}'")
    if _sequence(raw.get("system"), "system requirements"):
        errors.append("system runtime requirements are not supported")
    return "; ".join(errors) if errors else None


def _load_definition(
    mod: _DiscoveredMod, resources: ResourceManager
) -> tuple[ModDefinition, ModuleType]:
    package_name = f"_maker_mod_{mod.id.encode('utf-8').hex()}"
    if package_name in sys.modules:
        raise RuntimeError(f"Mod '{mod.id}' is already loaded")
    package = ModuleType(package_name)
    package.__path__ = [str(mod.root)]  # type: ignore[attr-defined]
    package.__package__ = package_name
    sys.modules[package_name] = package
    try:
        module = _load_module(package, mod.root / "plugin.py", "plugin")
        factory = getattr(module, "create_mod", None)
        if not callable(factory):
            raise TypeError(f"{mod.manifest_path}: plugin.py needs create_mod()")
        definition = factory(ModLoadContext(mod.id, mod.root, resources))
        if not isinstance(definition, ModDefinition):
            raise TypeError(f"Mod '{mod.id}' create_mod() must return ModDefinition")
        return definition, package
    except BaseException:
        _remove_modules((package_name,))
        raise


def _load_module(package: ModuleType, path: Path, name: str) -> ModuleType:
    if not path.is_file():
        raise FileNotFoundError(f"missing Mod plugin: {path}")
    full_name = f"{package.__name__}.{name}"
    spec = importlib.util.spec_from_file_location(full_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load Mod plugin: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(full_name, None)
        raise
    return module


def _compose_config(
    base_config: Mapping[str, object],
    mods: Sequence[_DiscoveredMod],
    definitions: Mapping[str, ModDefinition],
) -> tuple[ConfigMap, dict[str, StateFactory]]:
    config = dict(base_config)
    states: dict[str, object] = {}
    events: dict[str, object] = {}
    speeds: dict[str, object] = {}
    factories: dict[str, StateFactory] = {}
    rules: list[tuple[_DiscoveredMod, str, Mapping[str, object]]] = []
    actions: list[dict[str, object]] = []

    for mod in mods:
        definition = definitions[mod.id]
        raw_states = _mapping(mod.manifest.get("states"), f"{mod.id}.states")
        if set(raw_states) != set(definition.state_factories):
            raise ValueError(
                f"Mod '{mod.id}' state manifest/factory mismatch: "
                f"declared={sorted(raw_states)}, provided={sorted(definition.state_factories)}"
            )
        for local_name, raw_state in raw_states.items():
            _validate_local(local_name, "state", mod.id)
            canonical = _qualify(mod.id, local_name)
            state = dict(_mapping(raw_state, f"{mod.id}.states.{local_name}"))
            speed = state.get("speed_profile")
            if isinstance(speed, str) and "/" not in speed:
                state["speed_profile"] = _qualify(mod.id, speed)
            state["transitions"] = {"on_event": {}}
            _insert(states, canonical, state, "state")
            factories[canonical] = definition.state_factories[local_name]
        for local_name, raw_event in _mapping(mod.manifest.get("events"), f"{mod.id}.events").items():
            _validate_local(local_name, "event", mod.id)
            _insert(events, _qualify(mod.id, local_name), raw_event, "event")
        for local_name, raw_speed in _mapping(
            mod.manifest.get("speed_profiles"), f"{mod.id}.speed_profiles"
        ).items():
            _validate_local(local_name, "speed profile", mod.id)
            _insert(speeds, _qualify(mod.id, local_name), raw_speed, "speed profile")
        for plural in ("routes", "actions"):
            for item in _sequence(mod.manifest.get(plural), f"{mod.id}.{plural}"):
                rules.append((mod, plural[:-1], _mapping(item, f"{mod.id}.{plural}")))

    profiles = _mapping(config.get("transition_profiles"), "transition_profiles")
    for mod, kind, raw in rules:
        allowed = (
            {"from", "event", "to", "transition"}
            if kind == "route"
            else {"from", "event", "action", "manifest"}
        )
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(
                f"Mod '{mod.id}' {kind} has unknown fields: {sorted(unknown)}"
            )
        source_name = _qualify(mod.id, _required_string(raw, "from", mod.manifest_path))
        source = states.get(source_name)
        if source is None:
            raise ValueError(f"Mod '{mod.id}' {kind} has unknown source '{source_name}'")
        event_name = _qualify(mod.id, _required_string(raw, "event", mod.manifest_path))
        if event_name not in events:
            raise ValueError(f"Mod '{mod.id}' {kind} has unknown event '{event_name}'")
        transitions = cast(dict[str, object], cast(dict[str, object], source)["transitions"])
        on_event = cast(dict[str, object], transitions["on_event"])
        if event_name in on_event:
            raise ValueError(f"duplicate rule for {source_name}, {event_name}")
        rule: dict[str, object] = {}
        if kind == "route":
            target = _qualify(mod.id, _required_string(raw, "to", mod.manifest_path))
            if target not in states:
                raise ValueError(f"Mod '{mod.id}' route has unknown target '{target}'")
            rule["to"] = target
            if "transition" in raw:
                rule["transition"] = _normalize_transition(raw["transition"], profiles)
        else:
            action = _required_string(raw, "action", mod.manifest_path)
            rule["action"] = action
            actions.append({
                "from": source_name,
                "event": event_name,
                "action": action,
                "manifest": dict(_mapping(raw.get("manifest"), "action manifest")),
            })
        on_event[event_name] = rule

    _validate_event_bindings(states, events)
    for name, raw_state in states.items():
        speed = cast(Mapping[str, object], raw_state).get("speed_profile")
        if speed is not None and speed not in speeds:
            raise ValueError(f"state '{name}' references unknown speed profile '{speed}'")
    initial = config.get("initial_state")
    if not isinstance(initial, str) or initial not in states:
        raise ValueError(f"initial_state references unavailable state: {initial!r}")
    config.update(states=states, remote_events=events, speed_profiles=speeds, actions=actions)
    return config, factories


def _validate_event_bindings(states: Mapping[str, object], events: Mapping[str, object]) -> None:
    bindings: dict[str, tuple[str, int | None]] = {}
    for name, raw in events.items():
        item = _mapping(raw, f"event {name}") if not isinstance(raw, str) else {"slot": raw}
        slot = item.get("slot")
        value = item.get("value")
        if not isinstance(slot, str) or not slot:
            raise ValueError(f"event '{name}' needs a slot")
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError(f"event '{name}'.value must be an integer")
        bindings[name] = (slot, cast(int | None, value))
    used: set[str] = set()
    for state_name, raw_state in states.items():
        transitions = cast(Mapping[str, object], raw_state)["transitions"]
        on_event = cast(Mapping[str, object], cast(Mapping[str, object], transitions)["on_event"])
        active: list[tuple[str, str, int | None]] = []
        for event_name in on_event:
            used.add(event_name)
            slot, value = bindings[event_name]
            for other, other_slot, other_value in active:
                if slot == other_slot and (value is None or other_value is None or value == other_value):
                    raise ValueError(
                        f"remote input conflict in '{state_name}': {other}, {event_name}"
                    )
            active.append((event_name, slot, value))
    unused = sorted(set(events) - used)
    if unused:
        raise ValueError(f"remote events have no routes or actions: {unused}")


def _normalize_transition(raw: object, profiles: Mapping[str, object]) -> object:
    if isinstance(raw, str):
        if raw not in profiles:
            raise ValueError(f"unknown transition profile '{raw}'")
        return raw
    if isinstance(raw, Mapping):
        value = dict(raw)
        profile = value.get("profile")
        if isinstance(profile, str) and profile not in profiles:
            raise ValueError(f"unknown transition profile '{profile}'")
        return value
    if raw is None:
        return None
    raise ValueError("transition must be a string or map")


def _read_requirements(raw: object, path: Path) -> tuple[_Requirement, ...]:
    result: list[_Requirement] = []
    for item in _sequence(raw, f"{path}: requires"):
        if isinstance(item, str):
            result.append(_Requirement(item))
            continue
        value = _mapping(item, f"{path}: requirement")
        mod_id = value.get("id")
        version = value.get("version")
        if not isinstance(mod_id, str) or not mod_id:
            raise ValueError(f"{path}: requirement needs id")
        if version is not None and not isinstance(version, str):
            raise ValueError(f"{path}: requirement version must be a string")
        result.append(_Requirement(mod_id, version))
    return tuple(result)


def _loaded(mod: _DiscoveredMod, status: str, error: str | None = None) -> LoadedMod:
    return LoadedMod(
        mod.id, mod.version, mod.root, mod.manifest_path,
        tuple(item.id for item in mod.requires), status, error,
    )


def _remove_modules(prefixes: Sequence[str]) -> None:
    for name in tuple(sys.modules):
        if any(name == prefix or name.startswith(f"{prefix}.") for prefix in prefixes):
            sys.modules.pop(name, None)


def _read_yaml(path: Path) -> object:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def _mapping(raw: object, context: str) -> Mapping[str, object]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping) or not all(isinstance(key, str) for key in raw):
        raise ValueError(f"{context} must be a string-keyed map")
    return cast(Mapping[str, object], raw)


def _sequence(raw: object, context: str) -> Sequence[object]:
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError(f"{context} must be a list")
    return raw


def _required_string(raw: Mapping[str, object], name: str, path: Path) -> str:
    value = raw.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path}: '{name}' must be a non-empty string")
    return value


def _validate_local(name: str, kind: str, mod_id: str) -> None:
    if not re.fullmatch(r"[a-z][a-z0-9_-]*", name):
        raise ValueError(f"Mod '{mod_id}' has invalid local {kind} '{name}'")


def _qualify(mod_id: str, name: str) -> str:
    return name if "/" in name else f"{mod_id}/{name}"


def _insert(target: dict[str, object], key: str, value: object, kind: str) -> None:
    if key in target:
        raise ValueError(f"duplicate {kind} '{key}'")
    target[key] = value


__all__ = ["LoadedMod", "ModRuntime", "load_mod_runtime"]
