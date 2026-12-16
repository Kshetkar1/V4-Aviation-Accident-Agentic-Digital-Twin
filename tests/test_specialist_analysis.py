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
    SpecialistClaim, SpecialistReply, SpecialistRunner, SpecialistUnavailable,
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

        runner = SpecialistRunner(open_session)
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
        result = SpecialistRunner(factory).run(self.route(context, no_choices=True))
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
                result = SpecialistRunner(Mock(side_effect=[wrong, general])).run(self.route(context))
                self.assertIsNone(result.attempts[0].reply)
                self.assertIsNotNone(result.attempts[0].error)
                self.assertEqual(result.attempts[1].reply, SpecialistReply())

    def test_unavailable_specialist_is_recorded_without_a_fabricated_reply(self) -> None:
        """Keep the failure visible when one role's session cannot answer."""
        context = RunController().prepare(self.record).prognosis
        wrong, general = Mock(), Mock()
        wrong.analyze.side_effect = SpecialistUnavailable("Simulated session failure.")
        general.analyze.return_value = SpecialistReply()
        result = SpecialistRunner(Mock(side_effect=[wrong, general])).run(self.route(context))
        self.assertEqual(result.attempts[0].error, "Simulated session failure.")
        self.assertIsNone(result.attempts[0].reply)
        self.assertEqual(result.attempts[1].reply, SpecialistReply())
