"""Read one Part 121 aircraft and event from a versioned NTSB Access archive."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess

from .narrative_setup import NarrativeRecord, RecordProvenance
from .p2_evidence import CaseKey, OfficialFinding, OfficialOutcome, OfficialReferences
from .p2_evidence import SourceProvenance, SourceRole


_DELIMITER = "\x1f"
# MDB Tools 1.0.1 binds fields into a 16 KiB buffer. Leave room for UTF-8
# boundaries and fail rather than handing a possibly truncated narrative to P1.
_MEMO_REVIEW_BYTES = 16_380


@dataclass(frozen=True)
class ArchiveAircraft:
    """Carry source metadata and a Box 1 input without the separate answer fields."""

    narrative: NarrativeRecord
    far_part: str
    event_date: str | None
    event_time_zone: str | None
    event_type: str | None
    event_country: str | None
    operating_schedule: str | None


class NtsbArchiveReader:
    """Read selected fields from an extracted MDB without exporting whole tables."""

    def __init__(self, database: Path, dataset_version: str) -> None:
        """Bind the reader to a local archive and its caller-supplied version ID."""
        if not dataset_version.strip():
            raise ValueError("A dataset version is required.")
        self._database = Path(database)
        self._dataset_version = dataset_version

    def _query(self, sql: str) -> bytes:
        """Return the body of one MDB Tools query, failing on CLI or framing errors."""
        result = subprocess.run(
            ["mdb-sql", "-PHF", "-d", _DELIMITER, str(self._database)],
            input=(sql + "\n").encode("ascii"),
            capture_output=True,
            timeout=30,
        )
        if result.returncode or result.stderr.strip():
            raise RuntimeError("NTSB archive query failed. Check the MDB path and schema.")
        if not result.stdout.startswith(b"\n") or not result.stdout.endswith(b"\n"):
            raise RuntimeError("Unexpected MDB Tools output format.")
        return result.stdout[1:]

    def _rows(self, sql: str, width: int) -> list[list[str]]:
        """Decode structured rows and detect separator collisions or malformed rows."""
        response = self._query(sql)
        if not response:
            return []
        body = response.decode("utf-8").removesuffix("\n")
        rows = [line.split(_DELIMITER) for line in body.split("\n")]
        if any(len(row) != width for row in rows):
            raise RuntimeError("Unexpected number of columns in NTSB archive rows.")
        return rows

    def _one_row(self, sql: str, width: int, table: str) -> list[str]:
        """Require one exact source row for fields with a unique key."""
        rows = self._rows(sql, width)
        if len(rows) != 1:
            raise ValueError(f"Expected one matching {table} row. Found {len(rows)}.")
        return rows[0]

    def _memo(self, column: str, aircraft_filter: str) -> str | None:
        """Preserve embedded newlines, whitespace, and punctuation in one memo field."""
        body = self._query(f"SELECT {column} FROM narratives WHERE {aircraft_filter}")
        text = body.removesuffix(b"\n")
        if len(text) >= _MEMO_REVIEW_BYTES:
            raise ValueError(f"{column} needs a reader that can verify the full memo.")
        return text.decode("utf-8") or None

    @staticmethod
    def _filters(event_id: str, aircraft_key: int) -> tuple[str, str]:
        """Build exact predicates from validated keys for the MDB Tools CLI."""
        if re.fullmatch(r"[A-Za-z0-9_-]+", event_id) is None:
            raise ValueError("Expected an NTSB event identifier.")
        if type(aircraft_key) is not int or aircraft_key < 1:
            raise ValueError("Aircraft key must be a positive integer.")
        event_filter = f"ev_id = '{event_id}'"
        return event_filter, f"{event_filter} AND Aircraft_Key = {aircraft_key}"

    def _require_part121(self, aircraft_filter: str) -> tuple[str, str, str, str]:
        """Read aircraft metadata and reject rows outside the Part 121 source scope."""
        part, schedule, make, model = self._one_row(
            f"SELECT far_part, oper_sched, acft_make, acft_model FROM aircraft "
            f"WHERE {aircraft_filter}",
            4,
            "aircraft",
        )
        if part.strip() != "121":
            raise ValueError("The aircraft record is not coded as a Part 121 operation.")
        return part, schedule, make, model

    def read_aircraft(self, event_id: str, aircraft_key: int) -> ArchiveAircraft:
        """Read the narrative candidates and descriptive metadata for Box 1."""
        event_filter, aircraft_filter = self._filters(event_id, aircraft_key)
        part, schedule, make, model = self._require_part121(aircraft_filter)
        event_date, time_zone, kind, country = self._one_row(
            f"SELECT ev_date, ev_tmzn, ev_type, ev_country FROM events WHERE {event_filter}",
            4,
            "event",
        )
        narrative_keys = self._rows(
            f"SELECT Aircraft_Key FROM narratives WHERE {aircraft_filter}", 1
        )
        if len(narrative_keys) > 1:
            raise ValueError("The archive has duplicate narrative rows for this aircraft.")
        primary = fallback = None
        if narrative_keys:
            primary = self._memo("narr_accp", aircraft_filter)
            fallback = self._memo("narr_accf", aircraft_filter)
        provenance = RecordProvenance(
            self._dataset_version, event_id, str(aircraft_key), make or None, model or None
        )
        return ArchiveAircraft(
            NarrativeRecord(provenance, primary, fallback),
            part, event_date or None, time_zone or None, kind or None,
            country or None, schedule or None,
        )

    def read_references(self, event_id: str, aircraft_key: int) -> OfficialReferences:
        """Read separately requested findings and outcomes with their original codes."""
        event_filter, aircraft_filter = self._filters(event_id, aircraft_key)
        self._require_part121(aircraft_filter)
        (injury,) = self._one_row(
            f"SELECT ev_highest_injury FROM events WHERE {event_filter}", 1, "event"
        )
        (damage,) = self._one_row(
            f"SELECT damage FROM aircraft WHERE {aircraft_filter}", 1, "aircraft"
        )
        case = CaseKey(event_id, str(aircraft_key))

        def source(locator: str) -> SourceProvenance:
            """Attach the archive identity and row locator to a reference."""
            return SourceProvenance(
                case, self._dataset_version, self._dataset_version, locator,
                SourceRole.OFFICIAL_REFERENCE,
            )

        finding_rows = self._rows(
            f"SELECT finding_no, finding_code, Cause_Factor FROM Findings "
            f"WHERE {aircraft_filter}",
            3,
        )
        findings = tuple(
            OfficialFinding(source(f"Findings.finding_no={number}"), code, designation or None)
            for number, code, designation in sorted(finding_rows, key=lambda row: int(row[0]))
        )
        outcomes = [OfficialOutcome(source("aircraft.damage"), "aircraft damage", damage or None)]
        # The event-level injury field cannot identify injury severity per aircraft.
        if len(self._rows(f"SELECT Aircraft_Key FROM aircraft WHERE {event_filter}", 1)) == 1:
            outcomes.append(
                OfficialOutcome(source("events.ev_highest_injury"), "event highest injury", injury or None)
            )
        return OfficialReferences(case, findings, tuple(outcomes))
