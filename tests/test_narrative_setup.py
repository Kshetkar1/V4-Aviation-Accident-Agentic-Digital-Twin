"""Offline narrative selection and task setup checks using invented records."""

from dataclasses import FrozenInstanceError
import unittest

from aviation_twin.narrative_setup import (
    NarrativeExclusion,
    NarrativeRecord,
    NarrativeSelector,
    PreparedP1Run,
    RecordProvenance,
    RunController,
    SelectedNarrative,
)


class NarrativeSetupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.provenance = RecordProvenance(
            dataset_version="invented-export-v1",
            event_id="invented-event-1",
            aircraft_id="invented-aircraft-2",
            aircraft_make="Invented Make",
            aircraft_model="Invented Model",
        )
        self.controller = RunController()

    def test_primary_field_wins_and_is_preserved_in_full(self) -> None:
        primary = "  A blue indicator lit.\r\n\tThe indicator went dark.  "
        record = NarrativeRecord(self.provenance, primary, "A separate account.")
        result = self.controller.prepare(record)

        self.assertIsInstance(result, PreparedP1Run)
        self.assertEqual(
            result.diagnosis.narrative,
            SelectedNarrative(self.provenance, "narr_accp", primary),
        )

    def test_fallback_for_blank_missing_and_exported_null_values(self) -> None:
        fallback = "  The indicator flickered.\nIt went dark.\n"
        for primary in (None, "", " \t\r\n ", " Null ", "<NULL>", r"\N"):
            with self.subTest(primary=primary):
                result = self.controller.prepare(
                    NarrativeRecord(self.provenance, primary, fallback)
                )
                self.assertIsInstance(result, PreparedP1Run)
                self.assertEqual(
                    result.diagnosis.narrative,
                    SelectedNarrative(self.provenance, "narr_accf", fallback),
                )

    def test_only_whole_field_null_markers_are_treated_as_missing(self) -> None:
        controller = RunController(NarrativeSelector(null_markers=("MISSING",)))
        for primary, expected_field in (
            (" missing ", "narr_accf"),
            ("Missing indicator cover observed.", "narr_accp"),
        ):
            with self.subTest(primary=primary):
                result = controller.prepare(
                    NarrativeRecord(self.provenance, primary, "A separate account.")
                )
                self.assertIsInstance(result, PreparedP1Run)
                self.assertEqual(result.diagnosis.narrative.source_field, expected_field)

    def test_no_narrative_excludes_this_aircraft_record_with_reason(self) -> None:
        other_aircraft = RecordProvenance(
            self.provenance.dataset_version, self.provenance.event_id, "invented-aircraft-3"
        )
        self.assertIsInstance(
            self.controller.prepare(NarrativeRecord(other_aircraft, narr_accf="A light lit.")),
            PreparedP1Run,
        )
        for primary, fallback in ((None, None), ("\n\t", " "), ("NULL", r"\N")):
            with self.subTest(primary=primary, fallback=fallback):
                result = self.controller.prepare(
                    NarrativeRecord(self.provenance, primary, fallback)
                )
                self.assertIsInstance(result, NarrativeExclusion)
                self.assertEqual(result.provenance, self.provenance)
                self.assertEqual(
                    result.reason, "Both narr_accp and narr_accf are blank or missing."
                )

    def test_contexts_share_only_immutable_input_and_have_distinct_run_ids(self) -> None:
        record = NarrativeRecord(self.provenance, "A blue indicator lit.")
        result = self.controller.prepare(record)
        repeat = self.controller.prepare(record)
        self.assertIsInstance(result, PreparedP1Run)
        self.assertIsInstance(repeat, PreparedP1Run)
        diagnosis, prognosis = result.diagnosis, result.prognosis

        self.assertIsNot(diagnosis, prognosis)
        self.assertEqual((diagnosis.task, prognosis.task), ("diagnosis", "prognosis"))
        self.assertIs(diagnosis.narrative, prognosis.narrative)
        run_ids = {
            diagnosis.run_id,
            prognosis.run_id,
            repeat.diagnosis.run_id,
            repeat.prognosis.run_id,
        }
        self.assertEqual(len(run_ids), 4)
        with self.assertRaises(FrozenInstanceError):
            diagnosis.task = "prognosis"
        with self.assertRaises(FrozenInstanceError):
            diagnosis.narrative.text = "Changed evidence."
        with self.assertRaises(FrozenInstanceError):
            diagnosis.narrative.provenance.aircraft_id = "Changed aircraft."
        self.assertEqual(prognosis.narrative.text, "A blue indicator lit.")

    def test_both_contexts_are_retrospective_and_disable_retrieval(self) -> None:
        result = self.controller.prepare(NarrativeRecord(self.provenance, "A light lit."))
        self.assertIsInstance(result, PreparedP1Run)
        for context in (result.diagnosis, result.prognosis):
            with self.subTest(task=context.task):
                self.assertEqual(context.input_mode, "retrospective_full_narrative")
                self.assertTrue(context.potentially_answer_visible)
                self.assertFalse(context.web_enabled)
                self.assertFalse(context.external_references_enabled)
                self.assertFalse(context.history_enabled)
