import json
import os
import tempfile
import threading
import unittest
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from kernalagent.decision import CallJournal, DecisionContext, INCONCLUSIVE, decide, payload_for, recommendations
from kernalagent.model_api import ChatBackend, ModelFailure, ModelReply, model_settings


def fixture_context():
    evidence = {f"{scene}/ab/torch_builtin/1/complete.json": {"scenario": scene, "phase": "ab", "comparison": "torch_builtin"}
                for scene in ("synthetic", "resnet18")}
    assessments = {scene: {"torch_builtin": {"verdict": INCONCLUSIVE, "median_delta_ms": 0.001, "threshold_ms": 0.002}}
                   for scene in ("synthetic", "resnet18")}
    eligible = tuple({"action_id": scene, "kind": "benchmark_pair", "parameters": {"scenario": scene, "round_number": 3},
                      "evidence": [ref], "rationale": "fixture"} for scene, ref in zip(assessments, evidence))
    finish = {"action_id": "finish", "kind": "finish", "parameters": {"stop_reason": "early_uncertainty"},
              "evidence": list(evidence), "rationale": "fixture finish"}
    return DecisionContext("Prioritize ResNet-18 logits", 1, assessments, (*eligible, finish), evidence)


class Scripted:
    source = "test_double"

    def __init__(self, *contents):
        self.contents = iter(contents)
        self.roles = []

    def complete(self, role, settings, prompt, payload):
        self.roles.append(role)
        content = next(self.contents)
        if isinstance(content, Exception):
            raise content
        return ModelReply(json.dumps(content), {"total_tokens": 9})


class DecisionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.journal = CallJournal(Path(temporary.name) / "checks.sqlite3", "test")
        self.context = fixture_context()
        self.refs = list(self.context.evidence)

    def settings(self, mode="planner+reviewer", **limits):
        return model_settings(mode, "https://api.example.test/v1", "planner-fixture", "reviewer-fixture", **limits)

    def test_independent_review_redirects_canonical_tool_and_is_cached(self):
        backend = Scripted({"action_id": "a1", "rationale": "proposal", "evidence": ["e1"]},
                           {"verdict": "request_more_evidence", "scenario": "resnet18", "action_id": "a2",
                            "rationale": "deployment priority", "evidence": ["e2"]})
        choice, audit = decide(self.context, self.settings(), backend, self.journal, 13)
        self.assertEqual(choice["parameters"], self.context.eligible[1]["parameters"])
        self.assertEqual(choice["evidence"], [self.refs[1]])
        self.assertEqual(audit["decision_source"], "reviewer")
        self.assertEqual(backend.roles, ["planner", "reviewer"])
        self.assertEqual(decide(self.context, self.settings(), backend, self.journal, 13), (choice, audit))
        self.assertEqual(backend.roles, ["planner", "reviewer"])

    def test_unknown_citation_and_timeout_fall_back_and_limit_attempts(self):
        backend = Scripted(TimeoutError(), {"action_id": "resnet18", "rationale": "unknown reference", "evidence": ["fake"]})
        for turn, reason in enumerate(("timeout", "invalid_output", "call_limit"), start=1):
            choice, audit = decide(self.context, self.settings("planner", planner_calls=2), backend, self.journal, turn)
            self.assertEqual(choice["action_id"], "synthetic")
            self.assertEqual(audit["calls"][0]["reason"], reason)
        self.assertEqual(backend.roles, ["planner", "planner"])

    def test_reviewer_cannot_force_illegal_measurement_and_can_withhold(self):
        forced = DecisionContext(self.context.goal, 0, self.context.assessments, self.context.eligible[-1:], self.context.evidence)
        backend = Scripted({"verdict": "request_more_evidence", "scenario": "resnet18", "action_id": None,
                            "rationale": "budget exhausted", "evidence": [self.refs[1]]})
        choice, audit = decide(forced, self.settings(), backend, self.journal, 1)
        self.assertEqual(backend.roles, ["reviewer"])
        self.assertEqual(choice["kind"], "finish")
        strong = {"resnet18": {"torch_builtin": {"verdict": "候选更快"}}}
        self.assertEqual(recommendations(strong, self.context.evidence, audit["withheld"])["resnet18"]["torch_builtin"]["verdict"], INCONCLUSIVE)

    def test_interrupted_api_reservation_is_not_sent_again(self):
        with closing(self.journal.connect()) as connection, connection:
            connection.execute("INSERT INTO model_calls VALUES (?, ?, ?, ?)", ("test", 1, "planner", json.dumps({
                "turn": 1, "role": "planner", "status": "started", "attempted": True, "elapsed_ms": None, "usage": {},
            })))
        backend = Scripted()
        for turn, reason in ((1, "interrupted_call"), (2, "call_limit")):
            _, audit = decide(self.context, self.settings("planner", planner_calls=1), backend, self.journal, turn)
            self.assertEqual(audit["calls"][0]["reason"], reason)
        self.assertEqual(backend.roles, [])

    def test_chat_completions_transport_with_local_http_fixture(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append((self.path, self.headers["Authorization"], json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"choices":[{"message":{"content":"{}"}}],"usage":{"total_tokens":17}}')

            def log_message(self, format, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                settings = model_settings("planner+reviewer", f"http://127.0.0.1:{server.server_port}/v1", "one", "two",
                                          reasoning_effort="none", json_schema=True)
                payload, _, _ = payload_for(self.context)
                with patch.dict(os.environ, {"KERNALAGENT_API_KEY": "local-test-token"}):
                    for role in ("planner", "reviewer"):
                        self.assertEqual(ChatBackend().complete(role, settings, "Return JSON", payload).usage, {"total_tokens": 17})
            finally:
                server.shutdown()
                worker.join(timeout=5)
        self.assertEqual([(path, token, body["model"]) for path, token, body in requests],
                         [("/v1/chat/completions", "Bearer local-test-token", model) for model in ("one", "two")])
        for _, _, body in requests:
            self.assertEqual(body["reasoning_effort"], "none")
            self.assertEqual(body["response_format"]["type"], "json_schema")
        reviewer_fields = requests[1][2]["response_format"]["json_schema"]["schema"]["properties"]
        self.assertEqual(reviewer_fields["action_id"]["enum"], ["a1", "a2", None])
