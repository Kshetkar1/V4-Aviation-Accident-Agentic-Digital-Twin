"""Offline acceptance checks for preparing a task question before routing."""

import unittest
from unittest.mock import Mock

from aviation_twin.narrative_setup import NarrativeRecord, PreparedP1Run, RecordProvenance, RunController
from aviation_twin.routing_preparation import (
    AnomalyEncoder,
    AnomalyFocus,
    EvidenceSpan,
    PreparedRoutingInput,
    RoutingPreparationFailure,
    TaskQuestionPreparer,
)


NARRATIVE = (
    "During descent, the aircraft rolled abruptly left without a commanded turn. "
    "The crew reported light turbulence shortly before the roll."
)


class RoutingPreparationTests(unittest.TestCase):
    """Exercise the narrative setup handoff with separate offline encoders."""

    def setUp(self) -> None:
        """Prepare two task contexts from an invented preliminary narrative."""
        record = NarrativeRecord(
            RecordProvenance("invented-v1", "DEMO-ROLL", "AIRCRAFT-1"),
            narr_accp=NARRATIVE,
            narr_accf="The crew subsequently landed.",
        )
        self.run = RunController().prepare(record)
        self.assertIsInstance(self.run, PreparedP1Run)
        self.focus = AnomalyFocus(
            anomaly=EvidenceSpan(
                "the aircraft rolled abruptly left without a commanded turn", 16, 74
            ),
            phase=EvidenceSpan("descent", 7, 14),
        )
        self.diagnosis_encoder = Mock(spec=AnomalyEncoder)
        self.prognosis_encoder = Mock(spec=AnomalyEncoder)
        self.diagnosis_encoder.identify.return_value = self.focus
        self.prognosis_encoder.identify.return_value = self.focus
        self.preparer = TaskQuestionPreparer(self.diagnosis_encoder, self.prognosis_encoder)

    def test_prepares_grounded_questions_from_separate_contexts(self) -> None:
        """Each encoder gets its own task context and produces its task question."""
        diagnosis = self.preparer.prepare(self.run.diagnosis)
        prognosis = self.preparer.prepare(self.run.prognosis)

        self.diagnosis_encoder.identify.assert_called_once_with(self.run.diagnosis)
        self.prognosis_encoder.identify.assert_called_once_with(self.run.prognosis)
        self.assertIsInstance(diagnosis, PreparedRoutingInput)
        self.assertIsInstance(prognosis, PreparedRoutingInput)
        self.assertIs(diagnosis.context, self.run.diagnosis)
        self.assertIs(prognosis.context, self.run.prognosis)
        self.assertEqual(diagnosis.focus, self.focus)
        self.assertEqual(prognosis.focus, self.focus)
        self.assertEqual(
            diagnosis.question,
            "Which specific NTSB causal findings or contributing factors could explain "
            "the observed anomaly “the aircraft rolled abruptly left without a commanded turn”"
            " (flight phase: “descent”)?",
        )
        self.assertEqual(
            prognosis.question,
            "What recorded events and outcomes could follow after "
            "“the aircraft rolled abruptly left without a commanded turn” "
            "(flight phase: “descent”) during this same operational episode?",
        )

    def test_unresolved_anomaly_returns_failure_for_only_that_task(self) -> None:
        """Each unresolved result has an explicit reason and its own run ID."""
        self.prognosis_encoder.identify.return_value = None
        self.assertEqual(
            self.preparer.prepare(self.run.prognosis),
            RoutingPreparationFailure(
                self.run.prognosis.run_id, "prognosis", "Forecast start unresolved."
            ),
        )
        self.diagnosis_encoder.identify.assert_not_called()
        self.assertIsInstance(self.preparer.prepare(self.run.diagnosis), PreparedRoutingInput)
        self.diagnosis_encoder.identify.return_value = None
        self.assertEqual(
            self.preparer.prepare(self.run.diagnosis),
            RoutingPreparationFailure(
                self.run.diagnosis.run_id, "diagnosis", "Diagnosis anomaly unresolved."
            ),
        )

    def test_wrong_anomaly_offsets_fail_even_when_quote_exists_in_text(self) -> None:
        """A true quote at the wrong location cannot be passed on as evidence."""
        wrong_span = EvidenceSpan(self.focus.anomaly.quote, 15, 73)
        self.diagnosis_encoder.identify.return_value = AnomalyFocus(wrong_span)
        self.assertEqual(
            self.preparer.prepare(self.run.diagnosis),
            RoutingPreparationFailure(
                self.run.diagnosis.run_id,
                "diagnosis",
                "Anomaly passage does not match the narrative.",
            ),
        )

    def test_phase_quote_must_match_the_narrative(self) -> None:
        """A changed phase at valid offsets blocks question preparation."""
        self.diagnosis_encoder.identify.return_value = AnomalyFocus(
            self.focus.anomaly, EvidenceSpan("landing", 7, 14)
        )
        self.assertEqual(
            self.preparer.prepare(self.run.diagnosis),
            RoutingPreparationFailure(
                self.run.diagnosis.run_id,
                "diagnosis",
                "Flight phase passage does not match the narrative.",
            ),
        )

    def test_missing_phase_is_retained_as_unknown(self) -> None:
        """The question can name a supported anomaly without inventing a phase."""
        self.prognosis_encoder.identify.return_value = AnomalyFocus(self.focus.anomaly)
        prognosis = self.preparer.prepare(self.run.prognosis)

        self.assertIsInstance(prognosis, PreparedRoutingInput)
        self.assertIsNone(prognosis.focus.phase)
        self.assertNotIn("flight phase", prognosis.question)
