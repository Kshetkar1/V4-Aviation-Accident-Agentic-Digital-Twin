"""Collect and validate two independent specialist decisions for a P1 task."""

from dataclasses import dataclass
from typing import Optional, Protocol

from .box1 import TaskContext
from .routing_preparation import EvidenceSpan, PreparedRoutingInput


@dataclass(frozen=True)
class SpecialistRole:
    """Describe an approved role using its stable catalog ID."""

    role_id: str
    name: str
    description: str


@dataclass(frozen=True)
class RoutingRequest:
    """Give one router the full current narrative, question, and role catalog."""

    context: TaskContext
    question: str
    roles: tuple[SpecialistRole, ...]
    instructions: str = (
        "Select relevant specialist role IDs. Explain each choice and cite a "
        "verbatim passage with offsets when available."
    )


@dataclass(frozen=True)
class RoleSelection:
    """Record one specialist choice and the evidence the router cites for it."""

    role_id: str
    reason: str
    evidence: Optional[EvidenceSpan] = None


class RoutingUnavailable(Exception):
    """Signal an expected router failure that the caller can record."""


class SpecialistRouter(Protocol):
    """Define the interface for an independently supplied router."""

    def select(self, request: RoutingRequest) -> tuple[RoleSelection, ...]:
        """Return ordered choices or raise RoutingUnavailable on a failed request."""
        ...


@dataclass(frozen=True)
class RoutingAttempt:
    """Retain the decoded choices and any error for one router."""

    router_id: str
    selections: Optional[tuple[RoleSelection, ...]]
    error: Optional[str] = None


@dataclass(frozen=True)
class RoutingResult:
    """Keep both attempts and publish a specialist list only when both are valid."""

    request: RoutingRequest
    attempts: tuple[RoutingAttempt, RoutingAttempt]
    specialist_ids: Optional[tuple[str, ...]]


class DualRouter:
    """Run two selections on the same request, then merge validated role IDs."""

    def __init__(
        self,
        sol: SpecialistRouter,
        sonnet: SpecialistRouter,
        roles: tuple[SpecialistRole, ...],
    ) -> None:
        """Bind the two routers and a shared catalog that includes General."""
        self._sol = sol
        self._sonnet = sonnet
        self._roles = roles
        self._role_ids = frozenset(role.role_id for role in roles)
        if "general" not in self._role_ids or len(self._role_ids) != len(roles):
            raise ValueError("The role catalog must contain general and have unique IDs.")

    def route(self, prepared: PreparedRoutingInput) -> RoutingResult:
        """Route one prepared task and preserve both decisions before merging."""
        request = RoutingRequest(prepared.context, prepared.question, self._roles)
        sol = self._attempt("sol", self._sol, request)
        sonnet = self._attempt("sonnet", self._sonnet, request)
        attempts = (sol, sonnet)

        # A failed reply must stay visible rather than look like a successful merge.
        if sol.error is not None or sonnet.error is not None:
            return RoutingResult(request, attempts, None)

        choices = (sol.selections or ()) + (sonnet.selections or ())
        specialist_ids = tuple(dict.fromkeys([choice.role_id for choice in choices] + ["general"]))
        return RoutingResult(request, attempts, specialist_ids)

    def _attempt(
        self, router_id: str, router: SpecialistRouter, request: RoutingRequest
    ) -> RoutingAttempt:
        """Record a decoded reply or a correctable failure for one router."""
        try:
            selections = router.select(request)
        except RoutingUnavailable as error:
            return RoutingAttempt(router_id, None, str(error) or "Router unavailable.")

        if not isinstance(selections, tuple) or any(
            not isinstance(choice, RoleSelection) for choice in selections
        ):
            return RoutingAttempt(router_id, None, "Malformed specialist selection reply.")

        text = request.context.narrative.text
        for choice in selections:
            if not isinstance(choice.role_id, str) or choice.role_id not in self._role_ids:
                return RoutingAttempt(router_id, selections, f"Unknown specialist ID: {choice.role_id!r}.")
            if not isinstance(choice.reason, str) or not choice.reason.strip():
                return RoutingAttempt(router_id, selections, f"Missing reason for {choice.role_id}.")
            if choice.evidence is not None and (
                not isinstance(choice.evidence, EvidenceSpan) or not choice.evidence.matches(text)
            ):
                return RoutingAttempt(
                    router_id, selections, f"Evidence for {choice.role_id} does not match the narrative."
                )
        return RoutingAttempt(router_id, selections)
