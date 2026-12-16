"""Prepare one evidence-linked task question before P1 routing."""

from dataclasses import dataclass
from typing import Optional, Protocol, Union
from uuid import UUID

from .narrative_setup import Task, TaskContext


@dataclass(frozen=True)
class EvidenceSpan:
    """Identify a verbatim passage using zero-based, end-exclusive offsets."""

    quote: str
    start: int
    end: int

    def matches(self, text: str) -> bool:
        """Confirm the quote is nonblank and matches at the supplied offsets."""
        return (
            bool(self.quote.strip())
            and 0 <= self.start < self.end <= len(text)
            and text[self.start:self.end] == self.quote
        )


@dataclass(frozen=True)
class AnomalyFocus:
    """Carry the reported anomaly and phase passage, when the phase is known."""

    anomaly: EvidenceSpan
    phase: Optional[EvidenceSpan] = None


class AnomalyEncoder(Protocol):
    """Provide one task's anomaly or signal that it could not be resolved."""

    def identify(self, context: TaskContext) -> Optional[AnomalyFocus]:
        """Find the effect for diagnosis or the earliest supported anomaly for prognosis."""
        ...


@dataclass(frozen=True)
class PreparedRoutingInput:
    """Carry the original task, evidence, and question for a later router."""

    context: TaskContext
    focus: AnomalyFocus
    question: str


@dataclass(frozen=True)
class RoutingPreparationFailure:
    """Identify a task that could not produce a grounded question."""

    run_id: UUID
    task: Task
    reason: str


def _build_question(task: Task, focus: AnomalyFocus) -> str:
    """Fill the task's question template with verbatim evidence."""
    anomaly = f'“{focus.anomaly.quote}”'
    phase = f' (flight phase: “{focus.phase.quote}”)' if focus.phase else ""
    if task == "diagnosis":
        return (
            "Which specific NTSB causal findings or contributing factors could explain "
            f"the observed anomaly {anomaly}{phase}?"
        )
    return (
        f"What recorded events and outcomes could follow after {anomaly}{phase} "
        "during this same operational episode?"
    )


class TaskQuestionPreparer:
    """Use each task's encoder and verify its evidence before creating a question."""

    def __init__(
        self, diagnosis_encoder: AnomalyEncoder, prognosis_encoder: AnomalyEncoder
    ) -> None:
        """Bind an encoder to each task without giving it the other task's context."""
        self._encoders = {
            "diagnosis": diagnosis_encoder,
            "prognosis": prognosis_encoder,
        }

    def prepare(
        self, context: TaskContext
    ) -> Union[PreparedRoutingInput, RoutingPreparationFailure]:
        """Return a question with verified quote locations or an explicit failure."""
        focus = self._encoders[context.task].identify(context)
        if focus is None:
            reason = (
                "Diagnosis anomaly unresolved."
                if context.task == "diagnosis"
                else "Forecast start unresolved."
            )
            return RoutingPreparationFailure(context.run_id, context.task, reason)

        # A verbatim match establishes provenance. The encoder must justify the choice.
        text = context.narrative.text
        if not focus.anomaly.matches(text):
            return RoutingPreparationFailure(
                context.run_id, context.task, "Anomaly passage does not match the narrative."
            )
        if focus.phase is not None and not focus.phase.matches(text):
            return RoutingPreparationFailure(
                context.run_id, context.task, "Flight phase passage does not match the narrative."
            )

        return PreparedRoutingInput(context, focus, _build_question(context.task, focus))
