"""Select the current narrative and prepare the two isolated P1 tasks."""

from dataclasses import dataclass, field
from typing import Literal, Optional, Union
from uuid import UUID, uuid4


NarrativeField = Literal["narr_accp", "narr_accf"]
Task = Literal["diagnosis", "prognosis"]


@dataclass(frozen=True)
class RecordProvenance:
    """Identify the exact aircraft record within a versioned source dataset."""

    dataset_version: str
    event_id: str
    aircraft_id: str
    aircraft_make: Optional[str] = None
    aircraft_model: Optional[str] = None


@dataclass(frozen=True)
class NarrativeRecord:
    """Both narrative fields belong to this single event and aircraft record."""

    provenance: RecordProvenance
    narr_accp: Optional[str] = None
    narr_accf: Optional[str] = None


@dataclass(frozen=True)
class SelectedNarrative:
    """Retain the original text, source field, and aircraft record identity."""

    provenance: RecordProvenance
    source_field: NarrativeField
    text: str


@dataclass(frozen=True)
class NarrativeExclusion:
    """Keep the record identity and reason for the caller's exclusion ledger."""

    provenance: RecordProvenance
    reason: str = field(
        default="Both narr_accp and narr_accf are blank or missing.", init=False
    )


def _contains_narrative(text: str, null_markers: frozenset[str]) -> bool:
    """Check whether an exported field contains usable narrative text."""
    # Strip only for the presence check. Evidence offsets depend on the original text.
    normalized = text.strip().casefold()
    return bool(normalized) and normalized not in null_markers


class NarrativeSelector:
    """Choose one complete field using the null markers for the source export."""

    def __init__(
        self, null_markers: tuple[str, ...] = ("NULL", "<NULL>", r"\N")
    ) -> None:
        """Normalize the configured null markers for whole-field comparison."""
        self._null_markers = frozenset(marker.strip().casefold() for marker in null_markers)

    def select(self, record: NarrativeRecord) -> Union[SelectedNarrative, NarrativeExclusion]:
        """Prefer the preliminary narrative, then try the final narrative on the same record."""
        primary = record.narr_accp
        if primary is not None and _contains_narrative(primary, self._null_markers):
            return SelectedNarrative(record.provenance, "narr_accp", primary)

        fallback = record.narr_accf
        if fallback is not None and _contains_narrative(fallback, self._null_markers):
            return SelectedNarrative(record.provenance, "narr_accf", fallback)

        return NarrativeExclusion(record.provenance)


@dataclass(frozen=True)
class TaskContext:
    """A single task receives only the immutable input and its own run identity."""

    task: Task
    narrative: SelectedNarrative
    run_id: UUID = field(default_factory=uuid4, init=False)

    # Full narratives can reveal findings or outcomes. P1 admits only this evidence.
    input_mode: Literal["retrospective_full_narrative"] = field(
        default="retrospective_full_narrative", init=False
    )
    potentially_answer_visible: Literal[True] = field(default=True, init=False)
    web_enabled: Literal[False] = field(default=False, init=False)
    external_references_enabled: Literal[False] = field(default=False, init=False)
    history_enabled: Literal[False] = field(default=False, init=False)


@dataclass(frozen=True)
class PreparedP1Run:
    """The controller hands each task only its own context."""

    diagnosis: TaskContext
    prognosis: TaskContext


class RunController:
    """Select once and create both contexts, or return the exclusion."""

    def __init__(self, selector: Optional[NarrativeSelector] = None) -> None:
        """Accept a custom selector when an export uses different null markers."""
        self._selector = NarrativeSelector() if selector is None else selector

    def prepare(self, record: NarrativeRecord) -> Union[PreparedP1Run, NarrativeExclusion]:
        """Share the selected input while assigning a separate identity to each task."""
        narrative = self._selector.select(record)
        if isinstance(narrative, NarrativeExclusion):
            return narrative

        return PreparedP1Run(
            diagnosis=TaskContext(task="diagnosis", narrative=narrative),
            prognosis=TaskContext(task="prognosis", narrative=narrative),
        )
