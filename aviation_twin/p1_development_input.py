"""Decode one prepared P2 development record for P1 narrative selection."""

import json
from dataclasses import fields

from .narrative_setup import NarrativeRecord, RecordProvenance


def read_development_record(line: str) -> NarrativeRecord:
    """Accept only the development export schema and preserve original text."""
    row = json.loads(line)
    if not isinstance(row, dict) or set(row) != {"provenance", "narr_accp", "narr_accf"}:
        raise ValueError("Expected one P2 development record with narrative fields only.")

    provenance = row["provenance"]
    if not isinstance(provenance, dict) or set(provenance) != {
        field.name for field in fields(RecordProvenance)
    }:
        raise ValueError("Unexpected P2 provenance fields.")
    for name in ("dataset_version", "event_id", "aircraft_id"):
        if not isinstance(provenance[name], str) or not provenance[name].strip():
            raise ValueError(f"Missing or invalid provenance field {name}.")
    optional_values = (
        provenance["aircraft_make"], provenance["aircraft_model"],
        row["narr_accp"], row["narr_accf"],
    )
    if any(value is not None and not isinstance(value, str) for value in optional_values):
        raise ValueError("Make, model, and narrative values must be text or null.")
    return NarrativeRecord(RecordProvenance(**provenance), row["narr_accp"], row["narr_accf"])
