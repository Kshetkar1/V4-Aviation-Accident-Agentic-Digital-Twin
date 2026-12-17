"""Versioned current evidence and official references for one aircraft and event."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum


class SourceRole(Enum):
    """Identify the intended lane of a source record."""

    CURRENT_EVIDENCE = "current_evidence"
    OFFICIAL_REFERENCE = "official_reference"


class ObservationState(Enum):
    """Distinguish recorded presence, explicit absence and unresolved evidence."""

    PRESENT = "present"
    EXPLICITLY_ABSENT = "explicitly_absent"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CaseKey:
    """Identify one aircraft within an event."""

    event_id: str
    aircraft_id: str

    def __post_init__(self) -> None:
        """Require both parts of the case identity."""
        if not self.event_id.strip() or not self.aircraft_id.strip():
            raise ValueError("Event and aircraft IDs are required.")


@dataclass(frozen=True)
class SourceProvenance:
    """Locate a record in an exact source version and record known availability."""

    case: CaseKey
    dataset_version: str
    source_version: str
    locator: str
    role: SourceRole
    available_on: date | None = None

    def __post_init__(self) -> None:
        """Require a version and locator even when the availability date is unknown."""
        required_values = (self.dataset_version, self.source_version, self.locator)
        if any(not value.strip() for value in required_values):
            raise ValueError("Dataset version, source version and locator are required.")
        if not isinstance(self.role, SourceRole):
            raise ValueError("A source role is required.")


@dataclass(frozen=True)
class Observation:
    """Carry a preclassified observation with its definition and optional quotation."""

    source: SourceProvenance
    definition_id: str
    definition_version: str
    state: ObservationState
    quote: str | None = None
    start: int | None = None

    def __post_init__(self) -> None:
        """Require source support for presence or explicit absence."""
        if self.source.role is not SourceRole.CURRENT_EVIDENCE:
            raise ValueError("An observation requires a current evidence source.")
        if not self.definition_id.strip() or not self.definition_version.strip():
            raise ValueError("An observation definition and version are required.")
        if not isinstance(self.state, ObservationState):
            raise ValueError("An observation state is required.")
        # An unmentioned condition cannot be used as negative evidence.
        if self.quote is None:
            if self.state is not ObservationState.UNKNOWN or self.start is not None:
                raise ValueError("An unsupported observation must be unknown and have no offset.")
        elif not self.quote.strip() or self.start is None or self.start < 0:
            raise ValueError("A quotation requires text and a nonnegative start offset.")

    def matches_source_text(self, source_text: str) -> bool:
        """Check the quotation at its character offset in caller-supplied text."""
        if self.quote is None or self.start is None:
            return False
        return source_text.startswith(self.quote, self.start)


@dataclass(frozen=True)
class OfficialFinding:
    """Preserve a reference code and its source designation as supplied."""

    source: SourceProvenance
    code: str
    designation: str | None = None

    def __post_init__(self) -> None:
        """Require reference provenance and preserve codes as text."""
        if self.source.role is not SourceRole.OFFICIAL_REFERENCE:
            raise ValueError("A finding requires an official reference source.")
        if not isinstance(self.code, str) or not self.code.strip():
            raise ValueError("A finding code must be nonempty text.")


@dataclass(frozen=True)
class OfficialOutcome:
    """Preserve a named reference outcome with None for an unknown value."""

    source: SourceProvenance
    name: str
    value: str | None

    def __post_init__(self) -> None:
        """Require reference provenance and a named outcome."""
        if self.source.role is not SourceRole.OFFICIAL_REFERENCE:
            raise ValueError("An outcome requires an official reference source.")
        if not self.name.strip() or (self.value is not None and not self.value.strip()):
            raise ValueError("An outcome requires a name and either a value or None.")


@dataclass(frozen=True)
class CurrentEvidence:
    """Carry only the observations for one case across the analysis boundary."""

    case: CaseKey
    observations: tuple[Observation, ...]

    def __post_init__(self) -> None:
        """Freeze the observations and reject reference records and mismatched cases."""
        observations = tuple(self.observations)
        for item in observations:
            if not isinstance(item, Observation) or item.source.case != self.case:
                raise ValueError("Current evidence requires observations from the same case.")
        object.__setattr__(self, "observations", observations)


@dataclass(frozen=True)
class OfficialReferences:
    """Carry the separately held findings and outcomes for one case."""

    case: CaseKey
    findings: tuple[OfficialFinding, ...] = ()
    outcomes: tuple[OfficialOutcome, ...] = ()

    def __post_init__(self) -> None:
        """Freeze the references and reject observations and mismatched cases."""
        findings = tuple(self.findings)
        outcomes = tuple(self.outcomes)
        for item in findings:
            if not isinstance(item, OfficialFinding) or item.source.case != self.case:
                raise ValueError("References require official findings from the same case.")
        for item in outcomes:
            if not isinstance(item, OfficialOutcome) or item.source.case != self.case:
                raise ValueError("References require official outcomes from the same case.")
        object.__setattr__(self, "findings", findings)
        object.__setattr__(self, "outcomes", outcomes)
