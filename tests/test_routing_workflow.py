"""Exercise anomaly selection and specialist routing through a simulated JSON model exchange."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from aviation_twin.narrative_setup import NarrativeRecord, PreparedP1Run, RecordProvenance, RunController
from aviation_twin.routing_workflow import P1_ROLES, RoutingResultStore, RoutingWorkflow
from aviation_twin.routing_preparation import RoutingPreparationFailure


class RoutingWorkflowTests(unittest.TestCase):
    """Verify task isolation, routing, and private records end to end offline."""

    def setUp(self) -> None:
        """Give both tasks a shared invented narrative and a new private store."""
        self.text = (
            "During descent, the aircraft rolled abruptly left without a commanded turn. "
            "The crew reported light turbulence shortly before the roll."
        )
        record = NarrativeRecord(
            RecordProvenance("invented-v1", "DEMO-ROLL", "AIRCRAFT-1"),
            narr_accp=self.text,
        )
        self.run = RunController().prepare(record)
        self.assertIsInstance(self.run, PreparedP1Run)
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.requests = []
        self.sessions = []
        self.replies = {
            "anomaly": json.dumps({
                "anomaly": {"quote": "the aircraft rolled abruptly left without a commanded turn",
                            "start": 16, "end": 74},
                "phase": {"quote": "descent", "start": 7, "end": 14},
            }),
            "sol": json.dumps([{
                "role_id": "aerodynamics",
                "reason": "Unexpected roll.",
                "evidence": {"quote": "the aircraft rolled abruptly left without a commanded turn",
                             "start": 16, "end": 74},
            }]),
            "opus": json.dumps([
                {"role_id": "aerodynamics", "reason": "Review aircraft motion."},
                {"role_id": "weather", "reason": "The crew reported turbulence."},
            ]),
        }
        self.workflow = RoutingWorkflow(self.new_session, RoutingResultStore(self.directory))

    def new_session(self, run_id, stage):
        """Return a fresh offline session and record its request."""
        self.sessions.append((run_id, stage))

        def exchange(request: str) -> str:
            """Read the request and return that stage's invented reply."""
            self.requests.append((run_id, stage, json.loads(request)))
            return self.replies[stage]

        return exchange

    def test_workflow_saves_evidence_questions_and_both_routes_per_task(self) -> None:
        """Verify requests and saved artifacts from task setup through specialist routing."""
        diagnosis = self.workflow.run(self.run.diagnosis)
        prognosis = self.workflow.run(self.run.prognosis)
        self.assertEqual(len(P1_ROLES), 10)
        self.assertEqual(self.sessions, [
            (context.run_id, stage)
            for context in (self.run.diagnosis, self.run.prognosis)
            for stage in ("anomaly", "sol", "opus")
        ])
        self.assertEqual(self.requests[1][2], self.requests[2][2])
        self.assertEqual(self.requests[4][2], self.requests[5][2])
        self.assertIn("earliest supported anomaly", self.requests[3][2]["instructions"])
        self.assertIn("causal findings", self.requests[1][2]["question"])
        self.assertIn("events and outcomes", self.requests[4][2]["question"])
        for _, stage, request in self.requests:
            fields = {"task", "narrative", "input_mode", "web_enabled",
                      "external_references_enabled", "history_enabled", "instructions"}
            if stage != "anomaly":
                fields.update(("roles", "question"))
                self.assertEqual(len(request["roles"]), 10)
            self.assertEqual(set(request), fields)
            self.assertEqual(request["narrative"], self.text)
            self.assertFalse(request["web_enabled"])
            self.assertFalse(request["external_references_enabled"])
            self.assertFalse(request["history_enabled"])
        for context, result in ((self.run.diagnosis, diagnosis), (self.run.prognosis, prognosis)):
            record = json.loads(result.artifact.read_text(encoding="utf-8"))
            self.assertEqual(result.artifact.parent, self.directory / str(context.run_id))
            self.assertEqual(record["context"]["task"], context.task)
            self.assertEqual(record["preparation"]["focus"]["phase"]["quote"], "descent")
            self.assertEqual(record["routing"]["specialist_ids"],
                             ["aerodynamics", "weather", "general"])
            self.assertEqual([attempt["router_id"] for attempt in record["routing"]["attempts"]],
                             ["sol", "opus"])
            self.assertEqual(
                record["routing"]["attempts"][0]["selections"][0]["evidence"]["start"], 16
            )
            self.assertEqual([exchange["reply"] for exchange in record["exchanges"]],
                             list(self.replies.values()))

    def test_unresolved_or_malformed_anomaly_is_saved_without_routing(self) -> None:
        """An unresolved anomaly and a malformed reply each stop before routing."""
        for reply in ("null", '{"phase": null}'):
            with self.subTest(reply=reply):
                self.sessions.clear()
                self.replies["anomaly"] = reply
                result = self.workflow.run(self.run.prognosis)
                self.assertIsInstance(result.preparation, RoutingPreparationFailure)
                self.assertIsNone(result.routing)
                self.assertEqual(self.sessions, [(self.run.prognosis.run_id, "anomaly")])
                record = json.loads(result.artifact.read_text(encoding="utf-8"))
                self.assertEqual(record["exchanges"][0]["reply"], reply)
                self.assertIsNone(record["routing"])
                self.assertIsNone(result.preparation_artifact)
                self.assertIsNone(record["preparation_artifact"])

    def test_question_is_saved_before_either_router_session_opens(self) -> None:
        """Both routers can read the same complete preparation before any routing output."""
        snapshots = {}

        def observe_session(run_id, stage):
            """Inspect the saved record at the router session boundary."""
            if stage in ("sol", "opus"):
                records = list((self.directory / str(run_id)).glob("pre-routing-*.json"))
                self.assertEqual(len(records), 1)
                snapshots[stage] = json.loads(records[0].read_text(encoding="utf-8"))
                self.assertFalse(list(records[0].parent.glob("routing-*.json")))
            return self.new_session(run_id, stage)

        workflow = RoutingWorkflow(observe_session, RoutingResultStore(self.directory))
        result = workflow.run(self.run.diagnosis)
        record = json.loads(result.artifact.read_text(encoding="utf-8"))

        self.assertEqual(list(snapshots), ["sol", "opus"])
        self.assertEqual(snapshots["sol"], snapshots["opus"])
        self.assertEqual(snapshots["sol"], record["preparation"])
        self.assertEqual(snapshots["sol"]["question"], result.preparation.question)
        self.assertEqual(snapshots["sol"]["focus"]["anomaly"]["start"], 16)
        self.assertEqual(snapshots["sol"]["context"]["run_id"], str(self.run.diagnosis.run_id))
        self.assertEqual(record["preparation_artifact"], result.preparation_artifact.name)

    def test_interrupted_routing_leaves_the_prepared_question_on_disk(self) -> None:
        """A stop in the first router leaves the preparation available for review."""
        def interrupted_session(run_id, stage):
            """Interrupt after opening the Sol session and before returning a reply."""
            exchange = self.new_session(run_id, stage)
            if stage != "sol":
                return exchange

            def interrupt(request: str) -> str:
                """Simulate an interruption during the first routing request."""
                raise KeyboardInterrupt

            return interrupt

        workflow = RoutingWorkflow(interrupted_session, RoutingResultStore(self.directory))
        with self.assertRaises(KeyboardInterrupt):
            workflow.run(self.run.diagnosis)

        run_id = self.run.diagnosis.run_id
        self.assertEqual(self.sessions, [(run_id, "anomaly"), (run_id, "sol")])
        directory = self.directory / str(run_id)
        files = list(directory.glob("pre-routing-*.json"))
        self.assertEqual(len(files), 1)
        self.assertIn("causal findings", json.loads(files[0].read_text())["question"])
        self.assertFalse(list(directory.glob("routing-*.json")))

    def test_two_empty_replies_save_incomplete_result_and_both_replies(self) -> None:
        """Two abstentions leave specialist routing incomplete."""
        self.replies.update(sol="[]", opus="[]")
        result = self.workflow.run(self.run.diagnosis)
        record = json.loads(result.artifact.read_text(encoding="utf-8"))
        routing = record["routing"]

        self.assertIsNone(routing["specialist_ids"])
        self.assertEqual(routing["incomplete_reason"], "Both routers returned no specialist choices.")
        self.assertEqual(
            [(attempt["router_id"], attempt["selections"]) for attempt in routing["attempts"]],
            [("sol", []), ("opus", [])],
        )
        self.assertEqual([exchange["reply"] for exchange in record["exchanges"][1:]], ["[]", "[]"])

    def test_invalid_raw_reply_and_corrected_attempt_are_saved_separately(self) -> None:
        """A correction gets a new artifact and the original error remains visible."""
        valid_reply = self.replies["sol"]
        self.replies["sol"] = "invalid JSON"
        failed = self.workflow.run(self.run.diagnosis)
        self.assertIsNone(failed.routing.specialist_ids)
        self.assertIn("Malformed specialist reply", failed.routing.attempts[0].error)
        original = failed.artifact.read_text(encoding="utf-8")
        self.assertEqual(json.loads(original)["exchanges"][1]["reply"], "invalid JSON")
        self.replies["sol"] = valid_reply
        corrected = self.workflow.run(self.run.diagnosis)
        self.assertEqual(corrected.routing.specialist_ids, ("aerodynamics", "weather", "general"))
        self.assertNotEqual(failed.artifact, corrected.artifact)
        self.assertEqual(failed.artifact.read_text(encoding="utf-8"), original)
