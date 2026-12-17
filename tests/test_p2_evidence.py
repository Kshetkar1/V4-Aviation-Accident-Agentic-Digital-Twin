"""Check the P2 evidence contract using invented records."""

from dataclasses import FrozenInstanceError, asdict, replace
from datetime import date
import unittest

from aviation_twin.p2_evidence import (
    CaseKey,
    CurrentEvidence,
    Observation,
    ObservationState,
    OfficialFinding,
    OfficialOutcome,
    OfficialReferences,
    SourceProvenance,
    SourceRole,
)


class P2EvidenceTests(unittest.TestCase):
    """Exercise provenance, missingness and the analysis input boundary."""

    def setUp(self) -> None:
        """Create two differently versioned sources for one invented case."""
        self.case = CaseKey("invented-event-1", "invented-aircraft-2")
        self.current = SourceProvenance(
            self.case, "invented-export-3", "log-v1", "log/entry-4",
            SourceRole.CURRENT_EVIDENCE, date(2020, 1, 3),
        )
        self.reference = SourceProvenance(
            self.case, "invented-export-3", "report-v2", "report/assessment",
            SourceRole.OFFICIAL_REFERENCE,
        )
        self.observation = Observation(
            self.current, "indicator-lit", "1", ObservationState.PRESENT,
            "Blue light flashed.", 7,
        )
        self.finding = OfficialFinding(self.reference, "0007", "cause")
        self.outcome = OfficialOutcome(self.reference, "damage", "none")

    def test_records_preserve_source_version_and_availability(self) -> None:
        """Keep source identity, locator and date with the cited observation."""
        record = CurrentEvidence(self.case, (self.observation,)).observations[0]
        self.assertEqual(record.source.case, self.case)
        self.assertEqual(record.source.dataset_version, "invented-export-3")
        self.assertEqual(record.source.source_version, "log-v1")
        self.assertEqual(record.source.locator, "log/entry-4")
        self.assertEqual(record.source.available_on, date(2020, 1, 3))
        self.assertEqual(self.finding.source.source_version, "report-v2")
        self.assertIsNone(self.finding.source.available_on)

    def test_analysis_packet_contains_no_official_reference_records(self) -> None:
        """Serialize observation data separately from finding and outcome labels."""
        analysis = asdict(CurrentEvidence(self.case, (self.observation,)))
        references = OfficialReferences(self.case, (self.finding,), (self.outcome,))
        self.assertEqual(set(analysis), {"case", "observations"})
        self.assertEqual(analysis["observations"][0]["quote"], "Blue light flashed.")
        self.assertNotIn("report/assessment", repr(analysis))
        self.assertEqual(references.findings[0].code, "0007")
        self.assertEqual(references.findings[0].designation, "cause")
        self.assertEqual(references.outcomes[0].value, "none")

    def test_missing_values_do_not_become_absence(self) -> None:
        """Preserve unknown observations and outcomes alongside explicit negatives."""
        unknown = Observation(self.current, "audible-alert", "1", ObservationState.UNKNOWN)
        absent = Observation(
            self.current, "smoke", "1", ObservationState.EXPLICITLY_ABSENT,
            "No smoke visible.", 0,
        )
        evidence = CurrentEvidence(self.case, (unknown, absent))
        self.assertEqual(
            tuple(item.state for item in evidence.observations),
            (ObservationState.UNKNOWN, ObservationState.EXPLICITLY_ABSENT),
        )
        with self.assertRaises(ValueError):
            replace(unknown, state=ObservationState.EXPLICITLY_ABSENT)
        injury = OfficialOutcome(self.reference, "injury", None)
        references = OfficialReferences(self.case, outcomes=(self.outcome, injury))
        self.assertEqual(tuple(item.value for item in references.outcomes), ("none", None))

    def test_quotation_matches_only_at_the_recorded_offset(self) -> None:
        """Check spelling and position against the original caller-supplied text."""
        self.assertTrue(self.observation.matches_source_text("10:01. Blue light flashed."))
        self.assertFalse(self.observation.matches_source_text("Blue light flashed."))
        self.assertFalse(self.observation.matches_source_text("10:01. blue light flashed."))
        with self.assertRaises(ValueError):
            replace(self.observation, start=-1)

    def test_wrong_source_roles_are_rejected(self) -> None:
        """Reject construction with provenance from the opposite lane."""
        for item, source in (
            (self.observation, self.reference),
            (self.finding, self.current),
            (self.outcome, self.current),
        ):
            with self.subTest(item=type(item).__name__), self.assertRaises(ValueError):
                replace(item, source=source)

    def test_wrong_packet_types_and_case_keys_are_rejected(self) -> None:
        """Reject mixed content and require both the event and aircraft to match."""
        with self.assertRaises(ValueError):
            CurrentEvidence(self.case, (self.finding,))
        with self.assertRaises(ValueError):
            OfficialReferences(self.case, outcomes=(self.observation,))
        for other_case in (
            replace(self.case, aircraft_id="invented-aircraft-3"),
            replace(self.case, event_id="invented-event-2"),
        ):
            with self.subTest(other_case=other_case):
                with self.assertRaises(ValueError):
                    CurrentEvidence(other_case, (self.observation,))
                with self.assertRaises(ValueError):
                    OfficialReferences(other_case, (self.finding,))

    def test_incomplete_provenance_is_rejected(self) -> None:
        """Require an auditable locator, dataset version and exact source version."""
        for name in ("dataset_version", "source_version", "locator"):
            with self.subTest(field=name), self.assertRaises(ValueError):
                replace(self.current, **{name: " "})

    def test_packet_contents_are_immutable(self) -> None:
        """Snapshot a caller collection so later changes cannot alter the packet."""
        observations = [self.observation]
        packet = CurrentEvidence(self.case, observations)
        observations.clear()
        self.assertEqual(packet.observations, (self.observation,))
        with self.assertRaises(FrozenInstanceError):
            packet.observations = ()
