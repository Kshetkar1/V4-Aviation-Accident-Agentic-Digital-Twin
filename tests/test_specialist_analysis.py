"""Exercise P1 development input and specialist analysis with invented data."""

from dataclasses import asdict
import json
import unittest
from unittest.mock import Mock

from aviation_twin.narrative_setup import NarrativeRecord, RecordProvenance, RunController
from aviation_twin.p1_development_input import read_development_record
from aviation_twin.routing import DualRouter, RoleSelection, SpecialistRole
from aviation_twin.routing_preparation import AnomalyFocus, EvidenceSpan, TaskQuestionPreparer
from aviation_twin.specialist_analysis import (
    ClaimJudgment, SpecialistClaim, SpecialistReply, SpecialistRunner, SpecialistUnavailable,
)


class SpecialistAnalysisTests(unittest.TestCase):
    """Check the input contract, task isolation, and visible failures."""

    def setUp(self) -> None:
        """Build an invented case with a cited indication during taxi."""
        self.record = NarrativeRecord(
            RecordProvenance("invented-v1", "invented-event", "1", None, None),
            "  A blue lamp flashed during taxi.\r\n",
            None,
        )
        self.span = EvidenceSpan("A blue lamp flashed", 2, 21)
        self.roles = (
            SpecialistRole("electrical", "Electrical", "Review indications."),
            SpecialistRole("general", "General", "Review the evidence."),
        )
        fake_encoder = Mock()
        fake_encoder.identify.return_value = AnomalyFocus(self.span)
        self.question_preparer = TaskQuestionPreparer(fake_encoder, fake_encoder)
        self.reviewer = Mock(side_effect=self.approve_fixture_claim)

    def approve_fixture_claim(self, request, category, claim):
        """Supply a positive offline judgment for an existing acceptance fixture."""
        return ClaimJudgment(True, True if claim.evidence else None, "Accepted fixture entry.")

    def route(self, context, *, no_choices=False):
        """Use the existing routing object with two fixed, offline choices."""
        sol, opus = Mock(), Mock()
        sol.select.return_value = () if no_choices else (RoleSelection("electrical", "Lamp."),)
        opus.select.return_value = ()
        return DualRouter(sol, opus, self.roles).route(self.question_preparer.prepare(context))

    def test_p2_development_record_preserves_text_and_rejects_answer_fields(self) -> None:
        """Accept the exact export shape and reject injected evaluator fields."""
        document = asdict(self.record)
        self.assertEqual(read_development_record(json.dumps(document)), self.record)
        for field in ("narr_cause", "findings", "damage"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "narrative fields only"):
                read_development_record(json.dumps({**document, field: "invented answer"}))

    def test_tasks_open_independent_sessions_with_current_case_only(self) -> None:
        """Send each selected role its own task request and preserve its three sections."""
        contexts = RunController().prepare(self.record)
        reply = SpecialistReply(
            (SpecialistClaim("The lamp flashed.", (self.span,)),),
            (SpecialistClaim("A transient electrical fault is possible."),),
            ("The lamp circuit was not identified in the text.",),
        )
        sessions = []

        def open_session(run_id, role_id):
            """Use a new offline specialist for each role and run."""
            specialist = Mock()
            specialist.analyze.return_value = reply
            sessions.append((run_id, role_id, specialist))
            return specialist

        runner = SpecialistRunner(open_session, self.reviewer)
        for context in (contexts.diagnosis, contexts.prognosis):
            route = self.route(context)
            result = runner.run(route)
            self.assertEqual([a.reply for a in result.attempts], [reply, reply])
            for attempt in result.attempts:
                self.assertIs(attempt.request.context, context)
                self.assertEqual(attempt.request.question, route.request.question)
                self.assertFalse(context.history_enabled or context.web_enabled or context.external_references_enabled)
        self.assertEqual(
            [(run_id, role_id) for run_id, role_id, _ in sessions],
            [(context.run_id, role_id) for context in (contexts.diagnosis, contexts.prognosis)
             for role_id in ("electrical", "general")],
        )
        self.assertEqual(len({id(specialist) for _, _, specialist in sessions}), 4)

    def test_unresolved_routing_opens_no_specialists(self) -> None:
        """Stop at the routing boundary when both routers chose no roles."""
        factory = Mock()
        context = RunController().prepare(self.record).diagnosis
        result = SpecialistRunner(factory, self.reviewer).run(self.route(context, no_choices=True))
        self.assertTrue(result.routing_failure)
        self.assertEqual(result.attempts, ())
        factory.assert_not_called()

    def test_unverified_observation_becomes_a_visible_specialist_failure(self) -> None:
        """Reject a missing or mismatched citation without masking other replies."""
        context = RunController().prepare(self.record).diagnosis
        for evidence in ((), (EvidenceSpan("Wrong quote", 2, 13),)):
            with self.subTest(evidence=evidence):
                wrong, general = Mock(), Mock()
                wrong.analyze.return_value = SpecialistReply((SpecialistClaim("A claim.", evidence),))
                general.analyze.return_value = SpecialistReply()
                result = SpecialistRunner(Mock(side_effect=[wrong, general]), self.reviewer).run(self.route(context))
                self.assertIsNone(result.attempts[0].reply)
                self.assertIsNotNone(result.attempts[0].error)
                self.assertEqual(result.attempts[1].reply, SpecialistReply())

    def test_unavailable_specialist_is_recorded_without_a_fabricated_reply(self) -> None:
        """Keep the failure visible when one role's session cannot answer."""
        context = RunController().prepare(self.record).prognosis
        wrong, general = Mock(), Mock()
        wrong.analyze.side_effect = SpecialistUnavailable("Simulated session failure.")
        general.analyze.return_value = SpecialistReply()
        result = SpecialistRunner(Mock(side_effect=[wrong, general]), self.reviewer).run(self.route(context))
        self.assertEqual(result.attempts[0].error, "Simulated session failure.")
        self.assertIsNone(result.attempts[0].reply)
        self.assertEqual(result.attempts[1].reply, SpecialistReply())

    def test_review_filters_wrong_categories_and_irrelevant_exact_quotes(self) -> None:
        """Keep good entries and audit a recommendation and an unsupported observation."""
        context = RunController().prepare(self.record).diagnosis
        specialist, general = Mock(), Mock()
        observation = SpecialistClaim("The lamp flashed.", (self.span,))
        unsupported = SpecialistClaim("The crew replaced the lamp.", (self.span,))
        recommendation = SpecialistClaim("Inspect the lamp circuit.", (self.span,))
        specialist.analyze.return_value = SpecialistReply(
            (observation, unsupported), (recommendation,), ("Circuit identity was not given.",)
        )
        general.analyze.return_value = SpecialistReply()
        reviewer = Mock(side_effect=[
            ClaimJudgment(True, True, "The quote describes the flash."),
            ClaimJudgment(True, False, "A flash does not show the crew replaced the lamp."),
            ClaimJudgment(False, False, "An inspection recommendation is not an explanation."),
            ClaimJudgment(True, None, "The narrative leaves the circuit identity unresolved."),
        ])
        runner = SpecialistRunner(Mock(side_effect=[specialist, general]), reviewer)

        attempt = runner.run(self.route(context)).attempts[0]

        self.assertEqual(
            attempt.reply, SpecialistReply((observation,), (), ("Circuit identity was not given.",))
        )
        self.assertEqual([review.accepted for review in attempt.reviews], [True, False, False, True])
        self.assertIn(unsupported, attempt.submitted_reply.observations)
        self.assertIn(recommendation, attempt.submitted_reply.hypotheses)
        self.assertEqual(attempt.reviews[1].claim, unsupported)
        self.assertEqual(attempt.reviews[2].category, "hypothesis")
        self.assertIs(reviewer.call_args_list[0].args[0].context, context)

    def test_uncited_hypothesis_keeps_unknown_support_and_wrong_missing_item_is_rejected(self) -> None:
        """Retain a tentative hypothesis and reject an assertion filed as missing."""
        context = RunController().prepare(self.record).diagnosis
        specialist, general = Mock(), Mock()
        hypothesis = SpecialistClaim("A transient electrical fault is possible.")
        specialist.analyze.return_value = SpecialistReply(
            hypotheses=(hypothesis,), missing_information=("The lamp flashed.",)
        )
        general.analyze.return_value = SpecialistReply()
        reviewer = Mock(side_effect=[
            ClaimJudgment(True, None, "A possible explanation with no cited evidence."),
            ClaimJudgment(False, None, "This repeats a known observation."),
        ])
        attempt = SpecialistRunner(Mock(side_effect=[specialist, general]), reviewer).run(
            self.route(context)
        ).attempts[0]
        self.assertEqual(attempt.reply, SpecialistReply(hypotheses=(hypothesis,)))
        self.assertIsNone(attempt.reviews[0].judgment.evidence_supports)
        self.assertFalse(attempt.reviews[1].accepted)

    def test_failed_review_does_not_release_unreviewed_claims(self) -> None:
        """Withhold the reply when the reviewer is unavailable or omits a verdict."""
        context = RunController().prepare(self.record).diagnosis
        for judgment in (
            SpecialistUnavailable("Reviewer unavailable."),
            ClaimJudgment(True, None, "No support verdict for a cited observation."),
        ):
            with self.subTest(judgment=judgment):
                specialist, general = Mock(), Mock()
                specialist.analyze.return_value = SpecialistReply(
                    (SpecialistClaim("The lamp flashed.", (self.span,)),)
                )
                general.analyze.return_value = SpecialistReply()
                reviewer = Mock(side_effect=[judgment])
                attempt = SpecialistRunner(Mock(side_effect=[specialist, general]), reviewer).run(
                    self.route(context)
                ).attempts[0]
                self.assertIsNone(attempt.reply)
                self.assertIn("Claim review failed", attempt.error)
                self.assertEqual(attempt.submitted_reply, specialist.analyze.return_value)
