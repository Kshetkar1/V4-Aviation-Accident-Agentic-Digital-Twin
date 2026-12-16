"""Partition eligible whole events by occurrence date for the V4 comparison."""

from dataclasses import dataclass
from datetime import date
from typing import Iterable


@dataclass(frozen=True)
class EligibleEvent:
    """Represent one event after the caller has applied the eligibility rules."""

    event_id: str
    occurred_on: date


@dataclass(frozen=True)
class ChronologicalSplit:
    """Hold the earlier pool and the single later cohort shared by P1 and P3."""

    earlier: tuple[EligibleEvent, ...]
    later: tuple[EligibleEvent, ...]

    @property
    def cutoff(self) -> date:
        """Return the first reserved date, the exclusive boundary for history."""
        return self.later[0].occurred_on


def split_chronologically(events: Iterable[EligibleEvent]) -> ChronologicalSplit:
    """Reserve at least 30 percent of events and keep boundary-date ties together."""
    ordered = sorted(events, key=lambda event: (event.occurred_on, event.event_id))
    if len({event.event_id for event in ordered}) != len(ordered):
        raise ValueError("Provide only one eligible record per event ID.")

    boundary = len(ordered) * 7 // 10
    # Move the boundary back so that histories are strictly earlier than evaluation.
    while boundary and ordered[boundary - 1].occurred_on == ordered[boundary].occurred_on:
        boundary -= 1
    if not boundary:
        raise ValueError("The cohort needs distinct dates on both sides of the split.")

    return ChronologicalSplit(tuple(ordered[:boundary]), tuple(ordered[boundary:]))
