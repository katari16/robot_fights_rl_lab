"""Internal state-machine execution engine."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import yaml

from maker_l01_controller.framework.runtime.transition import compile_transition
from maker_l01_controller.framework.mod_api.state import StateBehavior
from maker_l01_controller.framework.mod_api.transition import (
    TransitionPlan,
    TransitionSession,
    TransitionSpec,
)

from maker_l01_controller.framework.mod_api import LoggerLike, RobotControlContext


ConfigMap = dict[str, object]


def load_state_machine_config(path: str) -> ConfigMap:
    with open(path, "r", encoding="utf-8") as config_file:
        data: object = yaml.safe_load(config_file) or {}
    if not isinstance(data, dict):
        raise ValueError(f"state machine config must be a YAML map: {path}")
    return cast(ConfigMap, data)


class RemoteEventAdapter:
    """Converts MotionCommands fields to named edge events."""

    def __init__(
        self,
        event_slots: Mapping[str, object],
        initial_values: Mapping[str, int] | None = None,
    ) -> None:
        self._event_slots = dict(event_slots)
        self._last_values = {name: 0 for name in self._event_slots}
        if initial_values:
            self._last_values.update(
                {
                    name: int(value)
                    for name, value in initial_values.items()
                    if name in self._last_values
                }
            )

    def extract_events(self, msg: object, sync_only: bool = False) -> list[str]:
        events: list[str] = []
        for event_name, slot_config in self._event_slots.items():
            if isinstance(slot_config, Mapping):
                slot_name = slot_config.get("slot")
                expected_value = slot_config.get("value")
            else:
                slot_name = slot_config
                expected_value = None
            if not isinstance(slot_name, str):
                raise ValueError(
                    f"remote event '{event_name}' must define a string slot"
                )
            value = int(getattr(msg, slot_name, 0))
            previous = self._last_values.get(event_name, 0)
            self._last_values[event_name] = value
            if sync_only:
                continue
            if expected_value is None and value != previous:
                events.append(event_name)
            elif (
                expected_value is not None
                and value == int(expected_value)
                and value != previous
            ):
                events.append(event_name)
        return events


@dataclass(frozen=True)
class ResolvedTransition:
    name: str
    plan: TransitionPlan


@dataclass(frozen=True)
class TransitionRule:
    to_state: str | None = None
    event: str | None = None
    action: str | None = None
    transition: ResolvedTransition | None = None


@dataclass
class PendingResourcePreparation:
    rule: TransitionRule
    trigger: str
    from_state: str


@dataclass
class ActiveTransition:
    from_state: 'StateBehavior[RobotControlContext]'
    to_state: 'StateBehavior[RobotControlContext]'
    transition: ResolvedTransition
    session: TransitionSession
    trigger: str


@dataclass(frozen=True)
class GraphDiagnostic:
    severity: str
    message: str


class RobotStateMachine:
    def __init__(
        self,
        ctx: 'RobotControlContext',
        config: Mapping[str, object],
        states: 'Mapping[str, StateBehavior[RobotControlContext]]',
        *,
        logger: 'LoggerLike',
        enter_initial: bool = True,
    ) -> None:
        self._ctx = ctx
        self._config = dict(config)
        self._states = dict(states)
        self._logger = logger
        self._profile_configs = self._parse_profile_configs(
            self._mapping(config.get("transition_profiles"), "transition_profiles")
        )
        self._profiles = {
            name: self._compile_profile(name, raw)
            for name, raw in self._profile_configs.items()
        }
        self._default_transition = self._read_default_transition(config)
        self._rules = self._parse_state_rules(
            self._mapping(config.get("states"), "states")
        )

        raw_initial = config.get("initial_state")
        initial = (
            str(raw_initial) if raw_initial is not None else next(iter(self._states))
        )
        if initial not in self._states:
            raise ValueError(
                f"unknown initial_state in state machine config: {initial}"
            )

        self._run_graph_checks(initial)
        self.current = self._states[initial]
        self.state_elapsed = 0.0
        self._preparing: PendingResourcePreparation | None = None
        self._active: ActiveTransition | None = None
        if enter_initial:
            self.current.on_enter(self._ctx)

    @property
    def current_state_id(self) -> int:
        return self.current.state_id

    @property
    def current_state_name(self) -> str:
        return self.current.name

    @property
    def in_transition(self) -> bool:
        return self._active is not None

    def update(self, dt: float, events: Iterable[str]) -> bool:
        self._handle_events(events)
        if self._active is not None:
            self._update_active_transition(dt)
            return True
        self.state_elapsed += dt
        return False

    def update_current_state(self, dt: float) -> None:
        if self._active is None:
            self.current.on_update(self._ctx, dt)
            # Commit READY resources only after the source state has completed
            # this cycle. Safety or replacement requests issued by on_update()
            # therefore always supersede a stale asynchronous preparation.
            self._poll_resource_preparation()

    def request_transition(
        self,
        to_state: str,
        trigger: str = "code",
        transition: TransitionSpec = None,
    ) -> bool:
        resolved = self._resolve_transition(transition, f"request:{trigger}:{to_state}")
        rule = TransitionRule(
            to_state=to_state,
            transition=resolved,
        )
        return self._begin_transition(rule, trigger)

    def snapshot(self) -> dict[str, object]:
        result: dict[str, object] = {
            "mode": self._runtime_mode(),
            "current": {
                "name": self.current.name,
                "id": self.current.state_id,
                "elapsed": self.state_elapsed,
            },
            "in_transition": self.in_transition,
            "transition": self._active_snapshot(),
            "preparing": self._preparing_snapshot(),
        }
        return result

    def _handle_events(self, events: Iterable[str]) -> None:
        event_set = set(events)
        for rule in self._rules.get(self.current.name, []):
            if rule.event not in event_set:
                continue
            if rule.action:
                self._run_action(rule.action)
            if not rule.to_state:
                return
            self._begin_transition(rule, rule.event or "")
            return

    def _begin_transition(self, rule: TransitionRule, trigger: str) -> bool:
        if rule.to_state is None:
            if rule.action:
                self._run_action(rule.action)
            return True
        if not self._can_enter_transition(rule, trigger):
            return False
        if rule.to_state == self.current.name:
            if self._active is not None:
                self._cancel_active_transition()
            self._cancel_resource_preparation()
            return True
        transition = rule.transition or self._default_transition
        to_state = self._states[rule.to_state]
        resource_status = self._request_state_resources(to_state)
        if resource_status == "failed":
            self._report_resource_failure(to_state)
            return False
        if resource_status != "ready":
            self._cancel_active_transition()
            self._cancel_resource_preparation()
            self._preparing = PendingResourcePreparation(
                rule=rule,
                trigger=trigger,
                from_state=self.current.name,
            )
            self._logger.info(
                "state transition queued for resource preparation: "
                f"from={self.current.name}, to={to_state.name}, trigger={trigger}"
            )
            return True
        return self._commit_transition(rule, trigger, transition, to_state)

    def _commit_transition(
        self,
        rule: TransitionRule,
        trigger: str,
        transition: ResolvedTransition,
        to_state: 'StateBehavior[RobotControlContext]',
    ) -> bool:
        self._cancel_active_transition()
        self._cancel_resource_preparation()
        self._logger.info(
            "state transition: "
            f"from={self.current.name}, to={to_state.name}, "
            f"plan={transition.name}, trigger={trigger}"
        )
        to_state.on_prepare(self._ctx, self.current)
        try:
            session = transition.plan.create_session(self._ctx, self.current, to_state)
        except Exception:
            to_state.on_prepare_cancel(self._ctx, self.current)
            raise
        self._active = ActiveTransition(
            from_state=self.current,
            to_state=to_state,
            transition=transition,
            session=session,
            trigger=trigger,
        )
        if session.duration <= 0.0:
            try:
                session.update(self._ctx, 0.0)
            except Exception:
                self._cancel_active_transition()
                raise
            self._finish_active_transition()
        return True

    def _poll_resource_preparation(self) -> None:
        preparing = self._preparing
        if preparing is None:
            return
        target_name = preparing.rule.to_state
        if target_name is None:
            self._preparing = None
            return
        to_state = self._states[target_name]
        resource_status = self._state_resource_status(to_state)
        if resource_status == "loading":
            return
        self._preparing = None
        if resource_status == "failed":
            self._report_resource_failure(to_state)
            return
        if self.current.name != preparing.from_state:
            self._logger.info(
                "discarded prepared state transition because source changed: "
                f"from={preparing.from_state}, current={self.current.name}, "
                f"to={to_state.name}"
            )
            return
        if not self._can_enter_transition(preparing.rule, preparing.trigger):
            return
        transition = preparing.rule.transition or self._default_transition
        self._commit_transition(
            preparing.rule,
            preparing.trigger,
            transition,
            to_state,
        )

    @staticmethod
    def _request_state_resources(
        state: 'StateBehavior[RobotControlContext]',
    ) -> str:
        resources = getattr(state, "required_resources", ())
        for resource in resources:
            if resource.status == "failed":
                return "failed"
        for resource in resources:
            if resource.status == "unloaded":
                resource.request()
        return RobotStateMachine._state_resource_status(state)

    @staticmethod
    def _state_resource_status(
        state: 'StateBehavior[RobotControlContext]',
    ) -> str:
        resources = getattr(state, "required_resources", ())
        statuses = tuple(resource.status for resource in resources)
        if "failed" in statuses:
            return "failed"
        if all(status == "ready" for status in statuses):
            return "ready"
        return "loading"

    def _can_enter_transition(self, rule: TransitionRule, trigger: str) -> bool:
        target_name = rule.to_state
        if target_name is None:
            return True
        if target_name not in self._states:
            raise ValueError(f"unknown transition target: {target_name}")
        if target_name == self.current.name:
            return True

        to_state = self._states[target_name]
        if not to_state.is_available(self._ctx):
            self._report_unavailable_state(to_state.name, trigger)
            return False
        transition = rule.transition or self._default_transition
        transition.plan.validate_states(self.current, to_state)
        return True

    def _update_active_transition(self, dt: float) -> None:
        active = self._active
        if active is None:
            return
        try:
            finished = active.session.update(self._ctx, dt)
        except Exception:
            self._cancel_active_transition()
            raise
        if finished:
            self._finish_active_transition()

    def _cancel_active_transition(self) -> None:
        active = self._active
        if active is None:
            return
        self._active = None
        active.to_state.on_prepare_cancel(self._ctx, active.from_state)

    def _cancel_resource_preparation(self) -> None:
        self._preparing = None

    def _finish_active_transition(self) -> None:
        active = self._active
        if active is None:
            return
        active.from_state.on_exit(self._ctx)
        self.current = active.to_state
        self.state_elapsed = 0.0
        self._active = None
        self.current.on_enter(self._ctx)

    def _report_resource_failure(
        self,
        state: 'StateBehavior[RobotControlContext]',
    ) -> None:
        resources = getattr(state, "required_resources", ())
        failures = [
            f"{resource.key.id}: {resource.error}"
            for resource in resources
            if resource.status == "failed"
        ]
        detail = "; ".join(failures) or "unknown resource error"
        self._logger.error(
            f"cannot enter state '{state.name}': resource preparation failed: "
            f"{detail}"
        )

    def _report_unavailable_state(self, state_name: str, trigger: str) -> None:
        message = (
            "state transition rejected because target is unavailable: "
            f"from={self.current.name}, target={state_name}, trigger={trigger}"
        )
        self._logger.warning(message)

    def _run_action(self, action_name: str) -> None:
        if not self.current.on_action(self._ctx, action_name):
            raise ValueError(f"state machine action has no handler: {action_name}")

    def _parse_profile_configs(
        self, raw_profiles: Mapping[str, object]
    ) -> dict[str, Mapping[str, object]]:
        profiles: dict[str, Mapping[str, object]] = {}
        for name, raw in raw_profiles.items():
            profiles[name] = self._mapping(raw, f"transition_profiles.{name}")
        return profiles

    def _read_default_transition(
        self, config: Mapping[str, object]
    ) -> ResolvedTransition:
        profile_name = config.get("default_transition")
        if not isinstance(profile_name, str) or not profile_name:
            raise ValueError("state machine config must define default_transition")
        profile = self._profiles.get(profile_name)
        if profile is None:
            raise ValueError(
                "default_transition references unknown profile " f"'{profile_name}'"
            )
        return profile

    def _compile_profile(
        self, name: str, raw: Mapping[str, object]
    ) -> ResolvedTransition:
        return ResolvedTransition(name=name, plan=compile_transition(name, raw))

    def _resolve_transition(
        self, spec: TransitionSpec, context: str
    ) -> ResolvedTransition:
        if spec is None:
            return self._default_transition
        if isinstance(spec, str):
            profile = self._profiles.get(spec)
            if profile is None:
                raise ValueError(
                    f"transition '{context}' references unknown profile '{spec}'"
                )
            return profile
        raw = dict(self._mapping(spec, context))
        base_name = raw.pop("profile", None)
        if base_name is None:
            merged: dict[str, object] = {}
        else:
            if not isinstance(base_name, str) or base_name not in self._profile_configs:
                raise ValueError(
                    f"transition '{context}' references unknown profile '{base_name}'"
                )
            merged = dict(self._profile_configs[base_name])
        merged.update(raw)
        name = f"inline:{context}"
        return self._compile_profile(name, merged)

    def _parse_state_rules(
        self, states_config: Mapping[str, object]
    ) -> dict[str, list[TransitionRule]]:
        result: dict[str, list[TransitionRule]] = {}
        for state_name, raw_state in states_config.items():
            if state_name not in self._states:
                raise ValueError(f"unknown state in state machine config: {state_name}")
            state = self._mapping(raw_state, f"states.{state_name}")
            transitions = self._mapping(
                state.get("transitions"), f"states.{state_name}.transitions"
            )
            rules = self._parse_event_rules(
                state_name,
                self._mapping(
                    transitions.get("on_event"),
                    f"states.{state_name}.transitions.on_event",
                ),
            )
            unknown = set(transitions) - {"on_event"}
            if unknown:
                raise ValueError(
                    f"states.{state_name}.transitions has unknown fields: "
                    f"{sorted(unknown)}"
                )
            result[state_name] = rules
        return result

    def _parse_event_rules(
        self, state_name: str, raw_rules: Mapping[str, object]
    ) -> list[TransitionRule]:
        rules: list[TransitionRule] = []
        for event, raw in raw_rules.items():
            if isinstance(raw, str):
                rules.append(
                    TransitionRule(
                        to_state=raw,
                        event=event,
                        transition=self._default_transition,
                    )
                )
                continue
            item = self._mapping(raw, f"{state_name}.{event}")
            unknown = set(item) - {"to", "action", "transition"}
            if unknown:
                raise ValueError(
                    f"{state_name}.{event} has unknown fields: {sorted(unknown)}"
                )
            rules.append(
                TransitionRule(
                    to_state=self._optional_string(item.get("to")),
                    event=event,
                    action=self._optional_string(item.get("action")),
                    transition=self._resolve_transition(
                        item.get("transition"), f"{state_name}.{event}"
                    ),
                )
            )
        return rules

    def validate_graph(self, initial: str) -> list[GraphDiagnostic]:
        diagnostics: list[GraphDiagnostic] = []
        declared_events = set(
            self._mapping(self._config.get("remote_events"), "remote_events")
        )
        edges = self._graph_edges()
        for from_name, to_name, label, rule in edges:
            if not to_name and not rule.action:
                diagnostics.append(
                    GraphDiagnostic(
                        "error",
                        f"state '{from_name}' transition '{label}' must define "
                        "either 'to' or 'action'",
                    )
                )
            if to_name and to_name not in self._states:
                diagnostics.append(
                    GraphDiagnostic(
                        "error",
                        f"state '{from_name}' transition '{label}' targets "
                        f"unknown state '{to_name}'",
                    )
                )
                continue
            if to_name and rule.transition:
                try:
                    rule.transition.plan.validate_states(
                        self._states[from_name], self._states[to_name]
                    )
                except ValueError as exc:
                    diagnostics.append(
                        GraphDiagnostic(
                            "error",
                            f"invalid transition {from_name} -> {to_name} via "
                            f"'{rule.transition.name}': {exc}",
                        )
                    )
            if rule.event and rule.event not in declared_events:
                diagnostics.append(
                    GraphDiagnostic(
                        "warning",
                        f"state '{from_name}' listens to undeclared remote "
                        f"event '{rule.event}'",
                    )
                )
        reachable = self._reachable_states(initial, edges)
        for state_name in self._states:
            if state_name not in reachable:
                diagnostics.append(
                    GraphDiagnostic(
                        "warning",
                        f"state '{state_name}' is unreachable from '{initial}'",
                    )
                )
            if not self._rules.get(state_name):
                diagnostics.append(
                    GraphDiagnostic(
                        "warning",
                        f"state '{state_name}' has no configured outgoing transitions",
                    )
                )
        diagnostics.append(
            GraphDiagnostic(
                "info",
                f"state graph loaded: {len(self._states)} states, "
                f"{len(edges)} transitions",
            )
        )
        return diagnostics

    def _run_graph_checks(self, initial: str) -> None:
        graph = self._mapping(self._config.get("graph"), "graph")
        unknown = set(graph) - {"validate"}
        if unknown:
            raise ValueError(f"graph has unknown fields: {sorted(unknown)}")
        validate = graph.get("validate", True)
        if not isinstance(validate, bool):
            raise ValueError("graph.validate must be a boolean")
        if not validate:
            return
        diagnostics = self.validate_graph(initial)
        for diagnostic in diagnostics:
            self._report_graph_diagnostic(diagnostic)
        errors = [item.message for item in diagnostics if item.severity == "error"]
        if errors:
            raise ValueError(
                "state machine graph validation failed: " + "; ".join(errors)
            )

    def _report_graph_diagnostic(self, diagnostic: GraphDiagnostic) -> None:
        if diagnostic.severity == "warning":
            self._logger.warning(diagnostic.message)
        elif diagnostic.severity == "error":
            self._logger.error(diagnostic.message)
        else:
            self._logger.info(diagnostic.message)

    def _graph_edges(self) -> list[tuple[str, str | None, str, TransitionRule]]:
        edges: list[tuple[str, str | None, str, TransitionRule]] = []
        for from_name, rules in self._rules.items():
            for rule in rules:
                label = rule.event or "transition"
                if rule.action:
                    label += f" / {rule.action}"
                transition_name = (
                    rule.transition.name
                    if rule.transition
                    else self._default_transition.name
                )
                if transition_name != self._default_transition.name:
                    label += f" [{transition_name}]"
                edges.append((from_name, rule.to_state, label, rule))
        return edges

    def _reachable_states(
        self,
        initial: str,
        edges: Sequence[tuple[str, str | None, str, TransitionRule]],
    ) -> set[str]:
        adjacency: dict[str, list[str]] = {}
        for source, target, _label, _rule in edges:
            if target:
                adjacency.setdefault(source, []).append(target)
        reachable: set[str] = set()
        stack = [initial]
        while stack:
            state = stack.pop()
            if state in reachable:
                continue
            reachable.add(state)
            stack.extend(adjacency.get(state, []))
        return reachable

    def _active_snapshot(self) -> dict[str, object] | None:
        active = self._active
        if active is None:
            return None
        return {
            "from": {"name": active.from_state.name, "id": active.from_state.state_id},
            "to": {"name": active.to_state.name, "id": active.to_state.state_id},
            "profile": active.transition.name,
            "type": active.transition.plan.type_name,
            "trigger": active.trigger,
            "elapsed": active.session.elapsed,
            "duration": active.session.duration,
            "progress": active.session.progress,
        }

    def _preparing_snapshot(self) -> dict[str, object] | None:
        preparing = self._preparing
        if preparing is None:
            return None
        target_name = preparing.rule.to_state
        target = self._states.get(target_name) if target_name is not None else None
        resources = getattr(target, "required_resources", ()) if target else ()
        return {
            "from": preparing.from_state,
            "to": target_name,
            "trigger": preparing.trigger,
            "resources": [
                {
                    "id": resource.key.id,
                    "status": resource.status,
                    "error": str(resource.error) if resource.error else None,
                }
                for resource in resources
            ],
            "transition": preparing.rule.transition.name
            if preparing.rule.transition
            else self._default_transition.name,
        }

    def _runtime_mode(self) -> str:
        if self._active is not None:
            return "transition"
        if self._preparing is not None:
            return "preparing"
        return "state"

    @staticmethod
    def _mapping(value: object, context: str) -> Mapping[str, object]:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError(f"{context} must be a map")
        if not all(isinstance(key, str) for key in value):
            raise ValueError(f"{context} keys must be strings")
        return cast(Mapping[str, object], value)

    @staticmethod
    def _optional_string(value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError(f"expected string, got {value!r}")
        return value
