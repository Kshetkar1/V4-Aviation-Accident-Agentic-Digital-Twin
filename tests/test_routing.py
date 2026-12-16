"""Test independent specialist routing with invented data and offline replies."""

import unittest
from unittest.mock import Mock

from aviation_twin.narrative_setup import NarrativeRecord, PreparedP1Run, RecordProvenance, RunController
from aviation_twin.routing import (
    DualRouter,
    RoleSelection,
    RoutingUnavailable,
    SpecialistRole,
    SpecialistRouter,
)
from aviation_twin.routing_preparation import (
    AnomalyEncoder,
    AnomalyFocus,
    EvidenceSpan,
    PreparedRoutingInput,
    TaskQuestionPreparer,
)


class DualRouterTests(unittest.TestCase):
    """Observe requests and results from task setup through specialist routing."""

    def setUp(self) -> None:
        """Create one invented report and distinct offline decisions."""
        self.text = (
            "During descent, the aircraft rolled abruptly left without a commanded turn. "
            "The crew reported light turbulence shortly before the roll."
        )
        record = NarrativeRecord(
            RecordProvenance("invented-v1", "DEMO-ROLL", "AIRCRAFT-1"),
            narr_accp=self.text,
        )
        run = RunController().prepare(record)
        self.assertIsInstance(run, PreparedP1Run)
        self.anomaly = EvidenceSpan(
            "the aircraft rolled abruptly left without a commanded turn", 16, 74
        )
        focus = AnomalyFocus(self.anomaly, EvidenceSpan("descent", 7, 14))
        diagnosis_encoder = Mock(spec=AnomalyEncoder)
        prognosis_encoder = Mock(spec=AnomalyEncoder)
        diagnosis_encoder.identify.return_value = focus
        prognosis_encoder.identify.return_value = focus
        preparer = TaskQuestionPreparer(diagnosis_encoder, prognosis_encoder)
        self.diagnosis = preparer.prepare(run.diagnosis)
        self.prognosis = preparer.prepare(run.prognosis)
        self.assertIsInstance(self.diagnosis, PreparedRoutingInput)
        self.assertIsInstance(self.prognosis, PreparedRoutingInput)

        self.roles = (
            SpecialistRole("aerodynamics", "Aerodynamics", "Review aircraft motion."),
            SpecialistRole("weather", "Weather", "Review reported atmospheric conditions."),
            SpecialistRole("general", "General", "Review the case across specialties."),
        )
        self.sol = Mock(spec=SpecialistRouter)
        self.opus = Mock(spec=SpecialistRouter)
        self.sol_choices = (
            RoleSelection("aerodynamics", "Review the unexpected roll.", self.anomaly),
        )
        self.opus_choices = (
            RoleSelection("aerodynamics", "Examine the reported motion."),
            RoleSelection("weather", "Review the turbulence report."),
        )
        self.sol.select.return_value = self.sol_choices
        self.opus.select.return_value = self.opus_choices
        self.router = DualRouter(self.sol, self.opus, self.roles)

    def test_routes_the_same_question_independently_and_preserves_each_reply(self) -> None:
        """Both routers see the same input, with no first response in the second request."""
        result = self.router.route(self.diagnosis)
        self.sol.select.assert_called_once_with(result.request)
        self.opus.select.assert_called_once_with(result.request)
        self.assertIs(self.sol.select.call_args.args[0], self.opus.select.call_args.args[0])
        self.assertEqual(result.request.context.narrative.text, self.text)
        self.assertEqual(result.request.question, self.diagnosis.question)
        self.assertEqual(result.request.roles, self.roles)
        self.assertEqual(
            [(attempt.router_id, attempt.selections, attempt.error) for attempt in result.attempts],
            [("sol", self.sol_choices, None), ("opus", self.opus_choices, None)],
        )
        self.assertEqual(result.specialist_ids, ("aerodynamics", "weather", "general"))

    def test_prognosis_request_preserves_its_own_context_and_general_appears_once(self) -> None:
        """A prognosis request has its own identity and excludes diagnosis output."""
        diagnosis_result = self.router.route(self.diagnosis)
        self.sol.select.return_value = (RoleSelection("general", "Review the full sequence."),)
        self.opus.select.return_value = (RoleSelection("general", "Review later events."),)
        prognosis_result = self.router.route(self.prognosis)

        request = prognosis_result.request
        self.assertIs(request.context, self.prognosis.context)
        self.assertNotEqual(request.context.run_id, diagnosis_result.request.context.run_id)
        self.assertEqual(request.context.task, "prognosis")
        self.assertEqual(request.question, self.prognosis.question)
        self.assertFalse(request.context.web_enabled)
        self.assertFalse(request.context.external_references_enabled)
        self.assertFalse(request.context.history_enabled)
        self.assertEqual(prognosis_result.specialist_ids, ("general",))

    def test_invalid_decisions_keep_the_other_attempt_and_block_the_merge(self) -> None:
        """Unknown IDs, missing reasons, and wrong evidence must be surfaced."""
        for choice, expected_error in (
            (RoleSelection("aerodynamcs", "Review motion."), "Unknown specialist ID"),
            (RoleSelection("weather", " "), "Missing reason"),
            (
                RoleSelection("weather", "Review conditions.", EvidenceSpan("clear skies", 0, 11)),
                "does not match the narrative",
            ),
        ):
            with self.subTest(choice=choice):
                self.sol.select.return_value = (choice,)
                result = self.router.route(self.diagnosis)
                self.assertIsNone(result.specialist_ids)
                self.assertIn(expected_error, result.attempts[0].error)
                self.assertEqual(result.attempts[0].selections, (choice,))
                self.assertEqual(result.attempts[1].selections, self.opus_choices)

    def test_one_empty_reply_can_be_combined_with_valid_choices(self) -> None:
        """One empty reply leaves the other router's valid choices usable."""
        for empty_router in (self.sol, self.opus):
            with self.subTest(empty_router=empty_router):
                self.sol.select.return_value = self.sol_choices
                self.opus.select.return_value = self.opus_choices
                empty_router.select.return_value = ()
                result = self.router.route(self.diagnosis)
                expected = ("aerodynamics", "weather", "general") if empty_router is self.sol else (
                    "aerodynamics", "general"
                )
                self.assertEqual(result.specialist_ids, expected)
                self.assertIsNone(result.incomplete_reason)

    def test_malformed_reply_and_unavailable_router_are_visible(self) -> None:
        """A malformed or unavailable reply produces an error and no merged list."""
        self.sol.select.return_value = {"role_id": "weather"}
        self.opus.select.side_effect = RoutingUnavailable("Test router unavailable.")
        result = self.router.route(self.diagnosis)

        self.assertIsNone(result.specialist_ids)
        self.assertEqual(result.attempts[0].error, "Malformed specialist selection reply.")
        self.assertEqual(result.attempts[1].error, "Test router unavailable.")
