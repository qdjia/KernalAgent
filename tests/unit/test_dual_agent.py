import json
import os
import tempfile
import threading
import unittest
from contextlib import closing
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from kernalagent.agent.decision import CallJournal, DecisionContext, INCONCLUSIVE, InvalidFacts, decide, payload_for, validate_choice
from kernalagent.agent.facts import fact_table, reason_options
from kernalagent.agent.model_api import ChatBackend, ModelFailure, ModelReply, model_settings


def fixture_context():
    scenes = ("synthetic", "resnet18")
    evidence = {f"{scene}/{phase}/torch_builtin/{number}/complete.json":
                {"scenario": scene, "phase": phase, "comparison": "torch_builtin", "correctness_passed": True}
                for scene in scenes for phase, numbers in (("aa", (1,)), ("ab", (1, 2))) for number in numbers}
    assessments = {scene: {"torch_builtin": {"verdict": INCONCLUSIVE, "median_delta_ms": -0.001, "threshold_ms": 0.002,
                                              "median_speedup": 0.96, "rounds": 2, "candidate": "nvrtc_fused"}}
                   for scene in scenes}
    eligible = tuple({"action_id": scene, "kind": "benchmark_pair", "parameters": {
        "scenario": scene, "round_number": 3, "comparison": "torch_builtin"},
                      "evidence": [ref for ref in evidence if ref.startswith(scene + "/")], "rationale": "fixture"}
                     for scene in scenes)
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
        self.facts = fact_table(self.context.assessments, self.context.evidence, self.context.remaining_budget)
        self.payload, self.action_ids, self.fact_ids = payload_for(self.context, self.facts)

    def proposal(self, index):
        item = self.payload["legal_actions"][index]
        return {"action_id": item["action_id"], **item["claims"][0]}

    def settings(self, mode="planner+reviewer", **limits):
        return model_settings(mode, "https://api.example.test/v1", "planner-fixture", "reviewer-fixture", **limits)

    def test_independent_review_redirects_canonical_tool_and_is_cached(self):
        backend = Scripted(self.proposal(0), {**self.proposal(1), "verdict": "request_more_evidence"})
        choice, audit = decide(self.context, self.settings(), backend, self.journal, 13)
        self.assertEqual(choice["parameters"], self.context.eligible[1]["parameters"])
        self.assertTrue(all(ref.startswith("resnet18/") for ref in choice["evidence"]))
        self.assertIn("-1.000 µs", choice["rationale"])
        self.assertEqual(audit["decision_source"], "reviewer")
        self.assertTrue(audit["calls"][1]["changed_final_action"])
        self.assertEqual(decide(self.context, self.settings(), backend, self.journal, 13), (choice, audit))
        self.assertEqual(backend.roles, ["planner", "reviewer"])

    def test_unknown_citation_and_timeout_fall_back_and_limit_attempts(self):
        backend = Scripted(TimeoutError(), {**self.proposal(1), "fact_ids": ["fake"]})
        for turn, reason in enumerate(("timeout", "invalid_facts", "call_limit"), start=1):
            choice, audit = decide(self.context, self.settings("planner", planner_calls=2), backend, self.journal, turn)
            self.assertEqual(choice["action_id"], "synthetic")
            self.assertEqual(audit["calls"][0]["reason"], reason)
        self.assertEqual(backend.roles, ["planner", "planner"])

    def test_reviewer_cannot_force_illegal_measurement_and_adaptive_skips(self):
        finish = {**self.context.eligible[-1], "parameters": {"stop_reason": "budget_exhausted"}}
        forced = replace(self.context, remaining_budget=0, eligible=(finish,))
        backend = Scripted({"verdict": "request_more_evidence", "action_id": "a1",
                            "reason_code": "budget_exhausted", "fact_ids": ["f1"]})
        choice, audit = decide(forced, self.settings(), backend, self.journal, 1)
        self.assertEqual(backend.roles, ["reviewer"])
        self.assertEqual(choice["kind"], "finish")
        self.assertEqual(audit["calls"][0]["status"], "fallback")
        _, fast = decide(forced, self.settings("adaptive"), backend, self.journal, 2)
        self.assertEqual(fast["routing"], {"planner": "only_legal_action", "reviewer": "budget_exhausted"})
        self.assertEqual(fast["calls"], [])

    def test_near_one_ratio_and_cross_scene_citations_are_rejected(self):
        wrong = [{**self.proposal(1), "reason_code": "speedup_near_zero"},
                 {**self.proposal(1), "fact_ids": self.proposal(0)["fact_ids"]},
                 {**self.proposal(1), "reason_code": "budget_exhausted", "fact_ids": ["f1"]}]
        backend = Scripted(*wrong)
        for turn in range(1, 4):
            choice, audit = decide(self.context, self.settings("planner"), backend, self.journal, turn)
            self.assertEqual(choice["action_id"], "synthetic")
            self.assertEqual(audit["calls"][0]["reason"], "invalid_facts")
        self.assertEqual(self.facts["resnet18/torch_builtin/speedup/2"]["value"], 0.96)

    def test_ms_and_microsecond_claims_cannot_be_mixed(self):
        noise = self.facts["resnet18/torch_builtin/noise/2"]
        noise.update(value=2, unit="µs")
        with self.assertRaises(InvalidFacts):
            validate_choice(self.context, self.facts, self.action_ids, self.fact_ids, self.proposal(1))

    def test_replacement_requires_passed_correctness(self):
        row = self.context.assessments["resnet18"]["torch_builtin"]
        row.update(verdict="候选更快", median_delta_ms=0.006, median_speedup=1.5)
        self.context.evidence["resnet18/ab/torch_builtin/1/complete.json"]["correctness_passed"] = False
        facts = fact_table(self.context.assessments, self.context.evidence, 1)
        finish = self.context.eligible[-1]
        self.assertFalse(any(option["reason_code"] == "replacement_supported" for option in reason_options(finish, facts)))
        refs = {f"f{i}": key for i, key in enumerate(facts, 1)}
        with self.assertRaises(InvalidFacts):
            validate_choice(self.context, facts, {"a3": "finish"}, refs, {
                "action_id": "a3", "reason_code": "replacement_supported",
                "fact_ids": [alias for alias, key in refs.items() if key.startswith("resnet18/")],
            })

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

    def test_remote_http_requires_the_configured_gateway_hostname(self):
        settings = model_settings("planner", "http://gateway.example.test/v1", "one")
        backend = ChatBackend()
        with patch.dict(os.environ, {"KERNALAGENT_API_KEY": "test-token", "KERNALAGENT_HTTP_GATEWAY_HOST": ""}):
            with patch("kernalagent.agent.model_api.build_opener") as opener:
                for host in ("", "gateway.example.test.other"):
                    os.environ["KERNALAGENT_HTTP_GATEWAY_HOST"] = host
                    with self.assertRaisesRegex(ModelFailure, "remote_api_requires_https_for_credentials") as error:
                        backend.complete("planner", settings, "Return JSON", {})
                    self.assertFalse(error.exception.attempted)
                opener.assert_not_called()

                os.environ["KERNALAGENT_HTTP_GATEWAY_HOST"] = "gateway.example.test"
                response = opener.return_value.open.return_value.__enter__.return_value
                response.read.return_value = b'{"choices":[{"message":{"content":"{}"}}]}'
                self.assertEqual(backend.complete("planner", settings, "Return JSON", {}).content, "{}")
                request = opener.return_value.open.call_args.args[0]
                self.assertEqual(request.full_url, "http://gateway.example.test/v1/chat/completions")
                self.assertEqual(request.get_header("Authorization"), "Bearer test-token")
                self.assertEqual(request.get_header("Accept"), "application/json")
                self.assertIs(json.loads(request.data)["stream"], False)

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
                with patch.dict(os.environ, {"KERNALAGENT_API_KEY": "local-test-token"}):
                    for role in ("planner", "reviewer"):
                        self.assertEqual(ChatBackend().complete(role, settings, "Return JSON", self.payload).usage, {"total_tokens": 17})
            finally:
                server.shutdown()
                worker.join(timeout=5)
        self.assertEqual([(path, token, body["model"]) for path, token, body in requests],
                         [("/v1/chat/completions", "Bearer local-test-token", model) for model in ("one", "two")])
        for _, _, body in requests:
            self.assertEqual(body["reasoning_effort"], "none")
            self.assertEqual(body["response_format"]["type"], "json_schema")
        reviewer_fields = requests[1][2]["response_format"]["json_schema"]["schema"]["properties"]
        self.assertEqual(reviewer_fields["action_id"]["enum"], ["a1", "a2", "a3"])
        self.assertIn("fact_ids", reviewer_fields)
