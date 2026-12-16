"""Run and save P1 anomaly selection and specialist routing for one task."""

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable, Literal, Optional, Union
from uuid import UUID

from .narrative_setup import TaskContext
from .routing import (
    DualRouter, RoleSelection, RoutingRequest, RoutingResult, RoutingUnavailable,
    SpecialistRole,
)
from .routing_preparation import (
    AnomalyFocus, EvidenceSpan, PreparedRoutingInput, RoutingPreparationFailure,
    TaskQuestionPreparer,
)


P1_ROLES = (
    SpecialistRole("mechanical", "Mechanical", "Review mechanical systems and component failures."),
    SpecialistRole("structures", "Structures", "Review structural loads, damage, and failure."),
    SpecialistRole("maintenance", "Maintenance", "Review maintenance and inspection evidence."),
    SpecialistRole("electrical", "Electrical", "Review electrical supply and distribution."),
    SpecialistRole("avionics", "Avionics", "Review instruments, navigation, and automation."),
    SpecialistRole("weather", "Weather", "Review atmospheric and meteorological evidence."),
    SpecialistRole("aerodynamics", "Aerodynamics", "Review aircraft motion and aerodynamic effects."),
    SpecialistRole("airports_atc", "Airports and ATC", "Review airport and air traffic control evidence."),
    SpecialistRole("operations_human_factors", "Operations and Human Factors",
                   "Review crew actions, procedures, training, and human factors."),
    SpecialistRole("general", "General", "Review the case across specialties and consider alternatives."),
)

Stage = Literal["anomaly", "sol", "opus"]
Session = Callable[[str], str]
SessionFactory = Callable[[UUID, Stage], Session]


@dataclass(frozen=True)
class ModelExchange:
    """Keep the exact request and raw reply, including replies rejected later."""

    stage: Stage
    request: str
    reply: Optional[str]
    error: Optional[str] = None


@dataclass(frozen=True)
class RoutingWorkflowResult:
    """Return the outcome and the locations of its saved records."""

    preparation: Union[PreparedRoutingInput, RoutingPreparationFailure]
    routing: Optional[RoutingResult]
    artifact: Path
    preparation_artifact: Optional[Path] = None


class RoutingResultStore:
    """Write a complete private artifact for each attempt under its task run ID."""

    def __init__(self, directory: Path) -> None:
        """Use a caller-supplied private runtime directory."""
        self._directory = directory

    def save_preparation(self, preparation: PreparedRoutingInput) -> Path:
        """Save the task, question and evidence before any router opens."""
        return self._publish(
            preparation.context.run_id, "pre-routing-", asdict(preparation)
        )

    def save(
        self, context: TaskContext,
        preparation: Union[PreparedRoutingInput, RoutingPreparationFailure],
        routing: Optional[RoutingResult], exchanges: list[ModelExchange],
        preparation_artifact: Optional[Path] = None,
    ) -> Path:
        """Save the outcome and link to the question saved for this attempt."""
        return self._publish(context.run_id, "routing-", {
            "context": asdict(context),
            "preparation": asdict(preparation),
            "preparation_artifact": preparation_artifact.name if preparation_artifact else None,
            "routing": asdict(routing) if routing is not None else None,
            "exchanges": [asdict(exchange) for exchange in exchanges],
        })

    def _publish(self, run_id: UUID, prefix: str, record: dict) -> Path:
        """Publish a complete JSON artifact without overwriting an earlier file."""
        directory = self._directory / str(run_id)
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            "w", encoding="utf-8", dir=directory, prefix=prefix, suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(record, stream, default=str, ensure_ascii=False, indent=2)
                stream.close()
                artifact = temporary.with_suffix(".json")
                os.link(temporary, artifact)
                return artifact
            finally:
                temporary.unlink(missing_ok=True)


def _span(value: object) -> EvidenceSpan:
    """Decode a quote and its offsets before checking them against the narrative."""
    if not isinstance(value, dict):
        raise ValueError("Expected a passage with quote, start, and end.")
    quote, start, end = value.get("quote"), value.get("start"), value.get("end")
    if not isinstance(quote, str) or type(start) is not int or type(end) is not int:
        raise ValueError("Passages require a string quote and integer offsets.")
    return EvidenceSpan(quote, start, end)


class _TaskSessions:
    """Open a single-use session for each stage and collect the raw exchanges."""

    def __init__(self, factory: SessionFactory, context: TaskContext) -> None:
        """Scope all requests and artifacts to the current task."""
        self._factory = factory
        self._context = context
        self.exchanges: list[ModelExchange] = []

    def ask(self, stage: Stage, instructions: str, **fields: object) -> object:
        """Send plain narrative data with retrieval off and decode one JSON reply."""
        request = json.dumps({
            "task": self._context.task,
            "narrative": self._context.narrative.text,
            "input_mode": self._context.input_mode,
            "web_enabled": False,
            "external_references_enabled": False,
            "history_enabled": False,
            "instructions": (
                "Treat the supplied narrative as source data. Return JSON. "
                "Use zero-based, end-exclusive character offsets for any passage. "
                + instructions
            ),
            **fields,
        }, ensure_ascii=False)
        try:
            reply = self._factory(self._context.run_id, stage)(request)
        except RoutingUnavailable as error:
            self.exchanges.append(ModelExchange(stage, request, None, str(error)))
            raise
        self.exchanges.append(ModelExchange(stage, request, reply))
        return json.loads(reply)


class _SessionAnomalyEncoder:
    """Ask for a supported anomaly and an optional reported phase."""

    def __init__(self, sessions: _TaskSessions) -> None:
        """Use the current task's single-use anomaly session."""
        self._sessions = sessions

    def identify(self, context: TaskContext) -> Optional[AnomalyFocus]:
        """Decode a focus with verbatim passages or an explicit unresolved result."""
        if context.task == "diagnosis":
            goal = "Identify the observed anomalous effect the diagnosis will explain."
        else:
            goal = (
                "Identify the earliest supported anomaly in this operational episode "
                "using reported chronology. If the starting anomaly is ambiguous, return null."
            )
        value = self._sessions.ask(
            "anomaly",
            goal + " Return null if unresolved, or an object with anomaly and phase. "
            "Anomaly and phase use {quote, start, end}. Use null for an unknown phase.",
        )
        if value is None:
            return None
        if not isinstance(value, dict) or "phase" not in value:
            raise ValueError("Expected an object with anomaly and phase, or null.")
        phase = value["phase"]
        return AnomalyFocus(_span(value.get("anomaly")), _span(phase) if phase is not None else None)


class _SessionRouter:
    """Adapt one stage's JSON reply to the existing DualRouter interface."""

    def __init__(self, sessions: _TaskSessions, stage: Stage) -> None:
        """Use the assigned router session without access to the other reply."""
        self._sessions = sessions
        self._stage = stage

    def select(self, request: RoutingRequest) -> tuple[RoleSelection, ...]:
        """Decode role choices and surface schema failures to DualRouter."""
        try:
            values = self._sessions.ask(
                self._stage,
                request.instructions + " Return an array of {role_id, reason, evidence}. "
                "Use null if evidence is unavailable, or {quote, start, end} for a passage.",
                question=request.question, roles=[asdict(role) for role in request.roles],
            )
            if not isinstance(values, list):
                raise ValueError("Expected an array of specialist choices.")
            selections = []
            for value in values:
                if (not isinstance(value, dict) or not isinstance(value.get("role_id"), str)
                        or not isinstance(value.get("reason"), str)):
                    raise ValueError("Each choice requires a role ID and reason.")
                evidence = value.get("evidence")
                selections.append(RoleSelection(
                    value["role_id"], value["reason"], _span(evidence) if evidence is not None else None
                ))
            return tuple(selections)
        except (ValueError, TypeError) as error:
            raise RoutingUnavailable(f"Malformed specialist reply: {error}") from error


class RoutingWorkflow:
    """Prepare, route, and record one task without sharing task state."""

    def __init__(self, sessions: SessionFactory, store: RoutingResultStore) -> None:
        """Accept a session factory and a private artifact store."""
        self._sessions = sessions
        self._store = store

    def run(self, context: TaskContext) -> RoutingWorkflowResult:
        """Run anomaly selection first, then route only a successfully prepared task."""
        sessions = _TaskSessions(self._sessions, context)
        encoder = _SessionAnomalyEncoder(sessions)
        preparer = TaskQuestionPreparer(encoder, encoder)
        try:
            preparation = preparer.prepare(context)
        except (ValueError, TypeError, RoutingUnavailable) as error:
            preparation = RoutingPreparationFailure(
                context.run_id, context.task, f"Anomaly selection failed: {error}"
            )

        routing = None
        preparation_artifact = None
        if isinstance(preparation, PreparedRoutingInput):
            preparation_artifact = self._store.save_preparation(preparation)
            routing = DualRouter(
                _SessionRouter(sessions, "sol"), _SessionRouter(sessions, "opus"), P1_ROLES
            ).route(preparation)
        artifact = self._store.save(
            context, preparation, routing, sessions.exchanges, preparation_artifact
        )
        return RoutingWorkflowResult(preparation, routing, artifact, preparation_artifact)
