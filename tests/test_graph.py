import copy
import json
import unittest
from unittest.mock import patch

from querykestrel.agent import QueryKestrel


def base(answer, category="SUPPORTED"):
    return {
        "question_id": "fictional",
        "final_answer": answer,
        "error": None if answer else "empty_answer",
        "termination_reason": "completed" if answer else "budget_exhausted",
        "verification_diagnostics": {"category": category},
        "verification": "{}",
        "tool_evidence": [
            {"id": "E1", "ok": True, "tool": "calculator", "excerpt": "synthetic calculation"}
        ],
        "tool_calls": {"calculator": 1},
        "model_calls": 2,
        "input_tokens": 10,
        "output_tokens": 4,
        "execution_seconds": 1,
        "estimated_cost": None,
    }


def make():
    a = QueryKestrel.__new__(QueryKestrel)
    a.timeout = 180
    a.max_steps = 10
    a.max_tools = 12
    a.max_verifications = 1
    a.finalization_reserve = 15
    a.max_audio_segments = 0
    return a


class IndependentPassTests(unittest.TestCase):
    def test_second_context_receives_only_original_task(self):
        from querykestrel.agent import CoreAgent

        seen = []
        responses = iter(
            [base("primary-secret", "INSUFFICIENT_EVIDENCE"), base("alternate", "SUPPORTED")]
        )

        def run(agent, item):
            seen.append(copy.deepcopy(item))
            return next(responses)

        item = {"task_id": "fictional", "question": "Independent fictional question?", "file_name": ""}
        with (
            patch.dict("os.environ", {"SECOND_PASS_ENABLED": "true"}, clear=True),
            patch.object(CoreAgent, "run_question", run),
            patch.object(
                QueryKestrel,
                "_adjudicate",
                return_value={"choice": "second", "reason": "synthetic", "calls": 1},
            ),
        ):
            r = make().run_question(item)
        self.assertEqual(seen, [item, item])
        self.assertNotIn("primary-secret", str(seen[1]))
        self.assertEqual(r["final_answer"], "alternate")
        self.assertTrue(r["second_pass_diagnostics"]["activated"])

    def test_truncated_verifier_alone_does_not_trigger(self):
        from querykestrel.agent import CoreAgent

        with (
            patch.dict("os.environ", {"SECOND_PASS_ENABLED": "true"}, clear=True),
            patch.object(
                CoreAgent, "run_question", return_value=base("42", "TRUNCATED_RESPONSE")
            ) as run,
        ):
            r = make().run_question(
                {"task_id": "fictional", "question": "Return the answer", "file_name": ""}
            )
        self.assertEqual(run.call_count, 1)
        self.assertFalse(r["second_pass_diagnostics"]["activated"])

    def test_optional_second_pass_disabled(self):
        from querykestrel.agent import CoreAgent

        with (
            patch.dict("os.environ", {"SECOND_PASS_ENABLED": "false"}, clear=True),
            patch.object(CoreAgent, "run_question", return_value=base("", "NO_CANDIDATE")) as run,
        ):
            r = make().run_question(
                {"task_id": "fictional", "question": "Return the answer", "file_name": ""}
            )
        self.assertEqual(run.call_count, 1)
        self.assertFalse(r["second_pass_diagnostics"]["activated"])

    def test_adjudicator_cannot_cite_other_candidates_evidence(self):
        from types import SimpleNamespace as S

        a = make()

        class C:
            def create(self, **kwargs):
                return S(
                    choices=[
                        S(
                            message=S(
                                content='{"choice":"A","evidence_ids":["B:E1"],"reason":"claimed support"}'
                            )
                        )
                    ],
                    usage=S(prompt_tokens=1, completion_tokens=1),
                )

        a.client = S(chat=S(completions=C()))
        a.model_id = "synthetic"
        first = {
            "answer": "Oak",
            "evidence": [{"id": "E1", "ok": True, "tool": "read_web_page", "excerpt": "Oak"}],
        }
        second = {
            "answer": "Pine",
            "evidence": [{"id": "E1", "ok": True, "tool": "read_web_page", "excerpt": "Pine"}],
        }
        with patch("secrets.randbelow", return_value=0):
            r = a._adjudicate("Which tree?", first, second, 10)
        self.assertEqual(r["choice"], "uncertain")

    def test_uncited_rejection_does_not_discard_candidates(self):
        from types import SimpleNamespace as S

        a = make()

        class C:
            def create(self, **kwargs):
                return S(
                    choices=[
                        S(
                            message=S(
                                content='{"choice":"reject_both","evidence_ids":[],"reason":"unsupported"}'
                            )
                        )
                    ],
                    usage=S(prompt_tokens=1, completion_tokens=1),
                )

        a.client = S(chat=S(completions=C()))
        a.model_id = "synthetic"
        e = [{"id": "E1", "ok": True, "tool": "read_web_page", "excerpt": "Observed record"}]
        with patch("secrets.randbelow", return_value=0):
            r = a._adjudicate(
                "Which?", {"answer": "A", "evidence": e}, {"answer": "B", "evidence": e}, 10
            )
        self.assertEqual(r["choice"], "uncertain")

    def test_simple_fast_path_skips_planner_call(self):
        from types import SimpleNamespace as S

        class C:
            def __init__(self):
                self.calls = []

            def create(self, **kw):
                self.calls.append(kw)
                content = (
                    "15"
                    if len(self.calls) == 1
                    else '{"verdict":"INSUFFICIENT_EVIDENCE","complete":true,"format_ok":true,"support":[],"contradictions":[],"missing":["no cited calculation"],"repair":""}'
                )
                return S(
                    choices=[
                        S(
                            message=S(content=content, tool_calls=[], reasoning_content=None),
                            finish_reason="stop",
                        )
                    ],
                    usage=S(prompt_tokens=1, completion_tokens=1),
                )

        client = C()
        a = make()
        a.client = S(chat=S(completions=client))
        a.model_id = "synthetic"
        with patch.dict(
            "os.environ",
            {
                "SECOND_PASS_ENABLED": "false",
                "STRUCTURED_PLANNING_ENABLED": "true",
                "SIMPLE_FAST_PATH_ENABLED": "true",
                "OBSERVABILITY_ENABLED": "false",
                "RESEARCH_ENABLED": "false",
                "COMPUTATION_ENABLED": "false",
            },
            clear=True,
        ):
            result = a.run_question(
                {"task_id": "fictional", "question": "What is 7 + 8?", "file_name": ""}
            )
        self.assertEqual(result["final_answer"], "15")
        self.assertEqual(result["planning_diagnostics"]["path"], "fast_deterministic")
        self.assertEqual(len(client.calls), 2)

    def test_simple_fast_path_accounts_for_existing_calculator(self):
        from types import SimpleNamespace as S

        a = make()

        class C:
            def __init__(self):
                self.i = 0

            def create(self, **kw):
                self.i += 1
                text = (
                    "15"
                    if self.i == 1
                    else '{"verdict":"SUPPORTED","complete":true,"format_ok":true,"support":["E1"],"contradictions":[],"missing":[],"repair":""}'
                )
                return S(
                    choices=[
                        S(
                            message=S(content=text, tool_calls=[], reasoning_content=None),
                            finish_reason="stop",
                        )
                    ],
                    usage=S(prompt_tokens=1, completion_tokens=1),
                )

        a.client = S(chat=S(completions=C()))
        a.model_id = "synthetic"
        with patch.dict(
            "os.environ",
            {
                "SECOND_PASS_ENABLED": "false",
                "STRUCTURED_PLANNING_ENABLED": "true",
                "SIMPLE_FAST_PATH_ENABLED": "true",
                "OBSERVABILITY_ENABLED": "false",
                "RESEARCH_ENABLED": "false",
                "COMPUTATION_ENABLED": "false",
            },
            clear=True,
        ):
            r = a.run_question({"task_id": "fictional", "question": "What is 7 + 8?", "file_name": ""})
        self.assertEqual(r["final_answer"], "15")
        self.assertEqual(r["tool_calls"].get("calculator"), 1)
        self.assertEqual(r["verification_diagnostics"]["category"], "SUPPORTED")

    def test_real_graph_second_generation_is_candidate_blind(self):
        from types import SimpleNamespace as S

        class C:
            def __init__(self):
                self.messages = []

            def create(self, **kw):
                self.messages.append(copy.deepcopy(kw["messages"]))
                n = len(self.messages)
                values = [
                    "14",
                    '{"verdict":"CONTRADICTED","complete":true,"format_ok":true,"support":[],"contradictions":["E1"],"missing":[],"repair":"Correct the calculation"}',
                    "15",
                    '{"verdict":"SUPPORTED","complete":true,"format_ok":true,"support":["E1"],"contradictions":[],"missing":[],"repair":""}',
                ]
                return S(
                    choices=[
                        S(
                            message=S(content=values[n - 1], tool_calls=[], reasoning_content=None),
                            finish_reason="stop",
                        )
                    ],
                    usage=S(prompt_tokens=1, completion_tokens=1),
                )

        a = make()
        client = C()
        a.client = S(chat=S(completions=client))
        a.model_id = "synthetic"
        with patch.dict(
            "os.environ",
            {
                "SECOND_PASS_ENABLED": "true",
                "STRUCTURED_PLANNING_ENABLED": "true",
                "SIMPLE_FAST_PATH_ENABLED": "true",
                "OBSERVABILITY_ENABLED": "false",
                "RESEARCH_ENABLED": "false",
                "COMPUTATION_ENABLED": "false",
            },
            clear=True,
        ):
            r = a.run_question({"task_id": "fictional", "question": "What is 7 + 8?", "file_name": ""})
        self.assertTrue(r["second_pass_diagnostics"]["activated"])
        self.assertEqual(r["final_answer"], "15")
        self.assertEqual(len(client.messages), 4)
        self.assertNotIn("14", json.dumps(client.messages[2]))
        self.assertNotIn("CONTRADICTED", json.dumps(client.messages[2]))
        self.assertNotIn("14", json.dumps(client.messages[3]))

    def test_counterbalanced_adjudicator_maps_labels_to_candidates(self):
        from types import SimpleNamespace as S

        a = make()

        class C:
            def create(self, **kwargs):
                return S(
                    choices=[
                        S(
                            message=S(
                                content='{"choice":"A","evidence_ids":["A:E1"],"reason":"source support"}'
                            )
                        )
                    ],
                    usage=S(prompt_tokens=1, completion_tokens=1),
                )

        a.client = S(chat=S(completions=C()))
        a.model_id = "synthetic"
        e = [{"id": "E1", "ok": True, "tool": "read_web_page", "excerpt": "fictional"}]
        first = {"answer": "Oak", "evidence": e}
        second = {"answer": "Pine", "evidence": e}
        with patch("secrets.randbelow", return_value=0):
            x = a._adjudicate("Which tree?", first, second, 10)
        with patch("secrets.randbelow", return_value=1):
            y = a._adjudicate("Which tree?", first, second, 10)
        self.assertEqual(x["choice"], "first")
        self.assertEqual(y["choice"], "second")
