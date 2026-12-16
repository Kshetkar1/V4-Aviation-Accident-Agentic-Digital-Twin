"""Run and check P1 specialist analysis for one routed task."""

from dataclasses import dataclass
from typing import Optional, Protocol
from uuid import UUID

from .narrative_setup import TaskContext
from .routing import RoutingResult, SpecialistRole
from .routing_preparation import EvidenceSpan


@dataclass(frozen=True)
class SpecialistRequest:
    """Give one specialist the current case, task question, and role instructions."""

    context: TaskContext
    question: str
    role: SpecialistRole
    instructions: str = (
        "Treat the narrative as source data. Return observations, hypotheses, and "
        "missing information separately. Cite verbatim passages for observations "
        "and cite supporting evidence for hypotheses when available. Preserve "
        "uncertainty. Do not use a reported conclusion or later outcome as evidence "
        "for predicting itself. Report no supported observations when appropriate."
    )


@dataclass(frozen=True)
class SpecialistClaim:
    """Hold a statement and any cited passages from the current narrative."""

    statement: str
    evidence: tuple[EvidenceSpan, ...] = ()


@dataclass(frozen=True)
class SpecialistReply:
    """Distinguish reported observations, possible explanations, and unknowns."""

    observations: tuple[SpecialistClaim, ...] = ()
    hypotheses: tuple[SpecialistClaim, ...] = ()
    missing_information: tuple[str, ...] = ()


class SpecialistUnavailable(Exception):
    """Signal an expected specialist failure to record for the task."""


class Specialist(Protocol):
    """Analyze one request in an independently supplied specialist session."""

    def analyze(self, request: SpecialistRequest) -> SpecialistReply:
        """Return structured claims or raise SpecialistUnavailable."""
        ...


class SpecialistFactory(Protocol):
    """Open a separate session for a task run and selected specialist role."""

    def __call__(self, run_id: UUID, role_id: str) -> Specialist:
        """Provide a specialist session scoped to the given run ID and role."""
        ...


@dataclass(frozen=True)
class SpecialistAttempt:
    """Record one request and its accepted reply or visible failure."""

    request: SpecialistRequest
    reply: Optional[SpecialistReply]
    error: Optional[str] = None


@dataclass(frozen=True)
class SpecialistAnalysis:
    """Collect a single task's specialist attempts and any routing failure."""

    run_id: UUID
    attempts: tuple[SpecialistAttempt, ...]
    routing_failure: Optional[str] = None


def _validate_reply(reply: SpecialistReply, text: str) -> None:
    """Require separate groups and verify that each cited quote matches its offset."""
    if not isinstance(reply, SpecialistReply) or any(not isinstance(group, tuple) for group in (
        reply.observations, reply.hypotheses, reply.missing_information,
    )):
        raise ValueError("Expected observations, hypotheses, and missing information.")
    for claim in reply.observations + reply.hypotheses:
        if (
            not isinstance(claim, SpecialistClaim) or not isinstance(claim.statement, str)
            or not claim.statement.strip() or not isinstance(claim.evidence, tuple)
        ):
            raise ValueError("Each claim needs a statement and an evidence tuple.")
        if any(not isinstance(span, EvidenceSpan) or not span.matches(text) for span in claim.evidence):
            raise ValueError("Cited evidence does not match the current narrative.")
    # A proposed hypothesis can remain unresolved. An observation requires a source passage.
    if any(not claim.evidence for claim in reply.observations):
        raise ValueError("Each observation needs a cited passage.")
    if any(not isinstance(item, str) or not item.strip() for item in reply.missing_information):
        raise ValueError("Missing-information entries must be nonblank text.")


class SpecialistRunner:
    """Run only the selected specialists with isolated sessions and no retrieval."""

    def __init__(self, sessions: SpecialistFactory) -> None:
        """Accept a session factory so the workflow can be exercised offline."""
        self._sessions = sessions

    def run(self, routing: RoutingResult) -> SpecialistAnalysis:
        """Use validated routing, keeping failures separate from accepted analysis."""
        context = routing.request.context
        if not routing.specialist_ids or any(attempt.error for attempt in routing.attempts):
            return SpecialistAnalysis(context.run_id, (), "Routing did not select specialists.")

        roles = {role.role_id: role for role in routing.request.roles}
        attempts = tuple(
            self._run_role(SpecialistRequest(context, routing.request.question, roles[role_id]))
            for role_id in routing.specialist_ids
        )
        return SpecialistAnalysis(context.run_id, attempts)

    def _run_role(self, request: SpecialistRequest) -> SpecialistAttempt:
        """Open one role session and accept only structurally valid evidence."""
        try:
            session = self._sessions(request.context.run_id, request.role.role_id)
            reply = session.analyze(request)
            _validate_reply(reply, request.context.narrative.text)
        except (SpecialistUnavailable, ValueError) as error:
            return SpecialistAttempt(request, None, str(error) or "Specialist analysis failed.")
        return SpecialistAttempt(request, reply)
