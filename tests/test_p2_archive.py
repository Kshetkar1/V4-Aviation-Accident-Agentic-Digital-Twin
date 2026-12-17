"""Test the archive reader offline with invented MDB Tools responses."""

from pathlib import Path
from subprocess import CompletedProcess
import unittest
from unittest.mock import patch

from aviation_twin.narrative_setup import NarrativeExclusion, RunController
from aviation_twin.p2_archive import NtsbArchiveReader


class ArchiveReaderTests(unittest.TestCase):
    """Verify scoped reads and the handoff to analysis and evaluation."""

    def setUp(self) -> None:
        """Use an invented file and respond to only the expected queries."""
        self.reader = NtsbArchiveReader(Path("invented.mdb"), "invented-release")
        self.responses = {
            "far_part, oper_sched, acft_make, acft_model": b"121\x1fSCHD\x1fExample\x1fModel 1\n",
            "ev_date, ev_tmzn, ev_type, ev_country": b"01/10/20 00:00:00\x1fUTC\x1fACC\x1fUSA\n",
            "Aircraft_Key FROM narratives": b"2\n",
            "narr_accp": b'  A lamp lit.\r\nIt blinked.\x1f"\n \n',
            "narr_accf": b"Another account.\n",
            "finding_no, finding_code, Cause_Factor": b"2\x1f0008\x1fF\n1\x1f0007\x1fC\n",
            "ev_highest_injury": b"NONE\n",
            "damage": b"\n",
            "Aircraft_Key FROM aircraft": b"2\n",
        }
        self.queries = []
        mock = patch("aviation_twin.p2_archive.subprocess.run", side_effect=self.reply)
        mock.start()
        self.addCleanup(mock.stop)

    def reply(self, argv, *, input, capture_output, timeout):
        """Simulate the tool's output framing and capture the queried scope."""
        sql = input.decode("ascii").strip()
        self.assertIn("ev_id = 'invented-event'", sql)
        self.queries.append(sql)
        for prefix, result in self.responses.items():
            if sql.startswith(f"SELECT {prefix}"):
                if prefix != "Aircraft_Key FROM aircraft" and "FROM events" not in sql:
                    self.assertIn("Aircraft_Key = 2", sql)
                return CompletedProcess(argv, 0, b"\n" + result, b"")
        self.fail(f"Unexpected query: {sql}")

    def test_preserves_complete_memo_and_prepares_two_contexts(self) -> None:
        """Preserve exact formatting and keep all reference fields out of analysis reads."""
        loaded = self.reader.read_aircraft("invented-event", 2)
        prepared = RunController().prepare(loaded.narrative)
        self.assertEqual(loaded.far_part, "121")
        self.assertEqual(loaded.narrative.provenance.dataset_version, "invented-release")
        self.assertEqual(loaded.narrative.provenance.aircraft_id, "2")
        self.assertEqual(prepared.diagnosis.narrative.text, '  A lamp lit.\r\nIt blinked.\x1f"\n ')
        self.assertEqual(prepared.diagnosis.narrative, prepared.prognosis.narrative)
        self.assertNotEqual(prepared.diagnosis.run_id, prepared.prognosis.run_id)
        self.assertFalse(any(
            token in query for query in self.queries
            for token in ("Findings", "injury", "damage", "narr_cause")
        ))

    def test_missing_narrative_and_blank_primary_follow_box1_rules(self) -> None:
        """Use the full fallback for a blank primary and exclude an absent narrative row."""
        self.responses["narr_accp"] = b"  \n"
        loaded = self.reader.read_aircraft("invented-event", 2)
        prepared = RunController().prepare(loaded.narrative)
        self.assertEqual(prepared.diagnosis.narrative.source_field, "narr_accf")
        self.assertEqual(prepared.diagnosis.narrative.text, "Another account.")

        self.responses["Aircraft_Key FROM narratives"] = b""
        self.queries.clear()
        loaded = self.reader.read_aircraft("invented-event", 2)
        self.assertIsInstance(RunController().prepare(loaded.narrative), NarrativeExclusion)
        self.assertFalse(any("narr_acc" in query for query in self.queries))

    def test_rejects_missing_or_non_part121_aircraft_before_reading_text(self) -> None:
        """Fail on an unknown aircraft or a different operating part at the first lookup."""
        for response in (b"", b"135\x1fSCHD\x1fExample\x1fModel 1\n"):
            with self.subTest(response=response):
                self.responses["far_part, oper_sched, acft_make, acft_model"] = response
                self.queries.clear()
                with self.assertRaises(ValueError):
                    self.reader.read_aircraft("invented-event", 2)
                self.assertEqual(len(self.queries), 1)

    def test_reads_references_separately_and_preserves_unknown_damage(self) -> None:
        """Preserve raw finding codes and an explicit no-injury code separately from missing damage."""
        refs = self.reader.read_references("invented-event", 2)
        self.assertEqual(
            [(item.code, item.designation) for item in refs.findings],
            [("0007", "C"), ("0008", "F")],
        )
        self.assertEqual([item.value for item in refs.outcomes], [None, "NONE"])
        self.assertFalse(any("narr_acc" in query for query in self.queries))

    def test_does_not_attach_event_injury_to_one_of_multiple_aircraft(self) -> None:
        """Keep an event-wide injury value out of a multi-aircraft reference packet."""
        self.responses["Aircraft_Key FROM aircraft"] = b"1\n2\n"
        refs = self.reader.read_references("invented-event", 2)
        self.assertEqual([item.name for item in refs.outcomes], ["aircraft damage"])

    def test_rejects_a_memo_that_may_have_been_truncated(self) -> None:
        """Stop rather than quietly passing an incomplete memo to Box 1."""
        self.responses["narr_accp"] = b"a" * 16_383 + b"\n"
        with self.assertRaisesRegex(ValueError, "verify the full memo"):
            self.reader.read_aircraft("invented-event", 2)

    def test_invalid_keys_never_reach_the_process(self) -> None:
        """Reject malformed event IDs and nonpositive aircraft keys before querying."""
        for event_id, aircraft_key in (("bad'id", 2), ("invented-event", 0)):
            with self.subTest(event_id=event_id, aircraft_key=aircraft_key):
                with self.assertRaises(ValueError):
                    self.reader.read_aircraft(event_id, aircraft_key)
        self.assertEqual(self.queries, [])
