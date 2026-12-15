import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from eval.compare_policy_backends import EVAL_PATH, approximate_tokens, main, pack_relevance_only
from eval.policy_answer_quality import (
    GENERATION_MAX_TOKENS, MODEL, TEMPERATURE, execute_plan,
    generation_request, judge_request, prepare_plan,
    usage_cost, validate_judgment, validate_plan,
)


def cases():
    return [c for c in json.loads(EVAL_PATH.read_text()) if c["category"].startswith("policy")]


def candidate(identifier=1, content="Selected policy.", score=2.):
    return {"chunk_id": identifier, "doc_filename": "refund_policy.md", "doc_title": "Refund Policy",
            "section_title": "Damaged or Defective Items", "content": content, "rerank_score": score}


async def fake_prepare(query, candidates, token_budget):
    packed = pack_relevance_only(candidates, token_budget)
    return {"packed_chunk_ids": packed["chunk_ids"], "context": packed["context"]}, {}


def assessment(row, answer="Eligible."):
    refused = row["expected_refusal"]
    return {
        "answer_refused": refused,
        "required_facts": [{"id": key, "correct": True, "answer_evidence": answer,
                            "context_available": None if refused else True}
                           for key in row["rubric"]["required_facts"]],
        "answer_claims": [] if refused else [{"claim": "Eligible.", "supported": True, "context_evidence": "Selected policy."}],
        "passages": [{"chunk_id": p["chunk_id"], "relevant": True, "reason": "Useful condition"} for p in row["passages"]],
    }


class FakeUsage:
    def model_dump(self, **kwargs):
        return {"input_tokens": 100, "output_tokens": 50, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}


class FakeClient:
    def __init__(self, rows, *, fail_at=None, truncate_at=None, bad_json_at=None):
        self.rows = rows
        self.calls = []
        self.fail_at, self.truncate_at, self.bad_json_at = fail_at, truncate_at, bad_json_at
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        index = len(self.calls) - 1
        if index == self.fail_at:
            raise TimeoutError("SECRET must never be serialized")
        row = self.rows[index // 2]
        text = "Eligible." if index % 2 == 0 else json.dumps(assessment(row))
        if index == self.bad_json_at:
            text = "invalid JSON"
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)], usage=FakeUsage(), model=MODEL,
            stop_reason="max_tokens" if index == self.truncate_at else "end_turn",
        )


class QualityPreparationTests(unittest.IsolatedAsyncioTestCase):
    @patch("eval.policy_answer_quality.retrieve_candidates")
    async def test_freezes_once_per_question_and_compares_three_arms_at_two_budgets(self, retrieve):
        retrieve.return_value = [candidate(), candidate(2, score=-1.)]
        prepare = AsyncMock(side_effect=fake_prepare)
        plan = await prepare_plan(cases(), prepare=prepare)
        self.assertEqual(retrieve.call_count, 4)
        self.assertEqual(prepare.await_count, 8)
        self.assertEqual(len(plan["rows"]), 20)
        self.assertEqual(sum(r["backend"] == "hybrid" for r in plan["rows"]), 4)
        self.assertEqual(plan["cost_estimate"]["generation_calls"], 20)
        self.assertEqual(plan["cost_estimate"]["judge_calls"], 20)
        for case in cases():
            rows = [r for r in plan["rows"] if r["case_id"] == case["id"]]
            self.assertEqual(len({r["candidate_pool_sha256"] for r in rows}), 1)
            for row in rows:
                if row["budget"] is not None:
                    self.assertLessEqual(approximate_tokens(row["context"]), row["budget"])
        self.assertEqual({(r["backend"], r["budget"]) for r in plan["rows"]}, {
            ("hybrid", None), ("relevance_only", 128), ("omneum", 128),
            ("relevance_only", 256), ("omneum", 256),
        })
        validate_plan(plan)

    @patch("eval.policy_answer_quality.retrieve_candidates", return_value=[])
    async def test_no_match_is_a_retrieval_failure_only_for_answerable_cases(self, retrieve):
        plan = await prepare_plan(cases(), prepare=AsyncMock())
        for row in plan["rows"]:
            self.assertEqual(row["retrieval_outcome"], "expected_no_match" if row["case_id"] == "eval-02" else "retrieval_failure")
            self.assertNotEqual(row["status"], "infrastructure_error")

    @patch("eval.policy_answer_quality.retrieve_candidates", side_effect=ConnectionError("SECRET"))
    async def test_database_failure_is_not_a_refusal_or_retrieval_miss(self, retrieve):
        plan = await prepare_plan(cases(), prepare=AsyncMock())
        self.assertTrue(all(r["status"] == "infrastructure_error" for r in plan["rows"]))
        self.assertTrue(all(r["retrieval_outcome"] == "infrastructure_error" for r in plan["rows"]))
        self.assertEqual(plan["cost_estimate"]["generation_calls"], 0)
        self.assertNotIn("SECRET", json.dumps(plan))

    @patch("eval.policy_answer_quality.retrieve_candidates", return_value=[candidate()])
    async def test_evaluator_failure_affects_only_omneum(self, retrieve):
        plan = await prepare_plan(cases()[:1], prepare=AsyncMock(side_effect=RuntimeError("SECRET")))
        self.assertEqual(sum(r["status"] == "infrastructure_error" for r in plan["rows"]), 2)
        self.assertEqual(plan["cost_estimate"]["generation_calls"], 3)

    async def test_changed_question_requires_rubric_review(self):
        changed = dict(cases()[0], query="different question")
        with self.assertRaises(ValueError):
            await prepare_plan([changed])

    @patch("eval.policy_answer_quality.retrieve_candidates", return_value=[candidate()])
    async def test_prompts_are_identical_and_reference_does_not_leak_to_generation(self, retrieve):
        plan = await prepare_plan(cases()[:1], prepare=fake_prepare)
        for row in plan["rows"]:
            generation = generation_request(row)
            judging = judge_request(row, "Eligible.")
            self.assertEqual(generation["model"], MODEL)
            self.assertEqual(generation["temperature"], TEMPERATURE)
            self.assertEqual(generation["thinking"], {"type": "disabled"})
            self.assertEqual(generation["max_tokens"], GENERATION_MAX_TOKENS)
            payload = json.loads(generation["messages"][0]["content"])
            self.assertEqual(set(payload), {"question", "policy_context"})
            self.assertIn("authoritative_reference", judging["messages"][0]["content"])
        self.assertEqual(len({generation_request(r)["system"] for r in plan["rows"]}), 1)


class PackingTests(unittest.TestCase):
    def test_relevance_packing_skips_oversized_passages_and_counts_rendered_labels(self):
        large = candidate(1, "long " * 1000)
        small = candidate(2)
        packed = pack_relevance_only([large, small], 40)
        self.assertEqual(packed["chunk_ids"], ["2"])
        self.assertLessEqual(approximate_tokens(packed["context"]), 40)
        self.assertIn("Selected policy.", packed["context"])
        self.assertEqual(pack_relevance_only([small], 0)["status"], "refused")

    def test_final_sale_rubric_requires_complementary_conditions(self):
        rubric = json.loads(Path("eval/policy_quality_rubric.json").read_text())["eval-03"]
        self.assertEqual(len(rubric["reference_sections"]), 2)
        self.assertEqual(set(rubric["required_facts"]), {
            "final_sale_exception", "full_refund", "report_deadline", "photo_evidence", "conditional_no_return",
        })


class ExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        with patch("eval.policy_answer_quality.retrieve_candidates", return_value=[candidate()]):
            self.plan = await prepare_plan(cases()[:1], budgets=(256,), prepare=fake_prepare)

    def execute(self, client, limit=10.):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run.json"
            report = execute_plan(self.plan, output, limit, client=client)
            self.assertTrue(output.with_suffix(".md").exists())
            self.assertEqual(json.loads(output.read_text())["run_status"], report["run_status"])
            return report

    async def test_complete_run_records_real_response_usage_and_separate_judge_cost(self):
        client = FakeClient(self.plan["rows"])
        report = self.execute(client)
        self.assertEqual(report["run_status"], "complete")
        self.assertEqual(len(client.calls), 6)
        for row in report["rows"]:
            self.assertEqual(row["generation"]["usage"]["input_tokens"], 100)
            self.assertEqual(row["judge"]["usage"]["output_tokens"], 50)
            self.assertEqual(row["metrics"]["answer_correctness"], 1.)
        self.assertAlmostEqual(report["recorded_cost_usd"], 6 * (100 * 3 + 50 * 15) / 1_000_000)
        self.assertEqual(report["paired_aggregate"]["256"]["complete_question_triplets"], 1)

    async def test_paid_timeout_stops_without_retry_and_never_becomes_a_correct_refusal(self):
        client = FakeClient(self.plan["rows"], fail_at=1)
        report = self.execute(client)
        self.assertEqual(len(client.calls), 2)
        self.assertTrue(report["billing_uncertain"])
        self.assertEqual(report["rows"][0]["evaluation_status"], "infrastructure_error")
        self.assertNotIn("metrics", report["rows"][0])
        self.assertTrue(all(r["evaluation_status"] == "not_run" for r in report["rows"][1:]))
        self.assertNotIn("SECRET", json.dumps(report))
        self.assertEqual(report["paired_aggregate"]["256"]["complete_question_triplets"], 0)

    async def test_truncation_retains_usage_without_false_scores(self):
        client = FakeClient(self.plan["rows"], truncate_at=5)
        report = self.execute(client)
        self.assertEqual(report["run_status"], "partial_failure")
        self.assertEqual(report["rows"][2]["evaluation_status"], "truncated")
        self.assertIn("usage", report["rows"][2]["judge"])
        self.assertNotIn("metrics", report["rows"][2])

    async def test_invalid_judge_json_is_not_zero_quality(self):
        report = self.execute(FakeClient(self.plan["rows"], bad_json_at=5))
        self.assertEqual(report["rows"][2]["evaluation_status"], "invalid_response")
        self.assertNotIn("metrics", report["rows"][2])

    async def test_no_execution_without_sufficient_explicit_approved_limit(self):
        client = FakeClient(self.plan["rows"])
        for limit in (0., -1., float("nan"), .000001):
            with self.assertRaises(ValueError):
                self.execute(client, limit)
        self.assertEqual(client.calls, [])

    async def test_tampered_plan_is_rejected_before_calls(self):
        self.plan["rows"][0]["context"] = "modified"
        client = FakeClient(self.plan["rows"])
        with self.assertRaises(ValueError):
            self.execute(client)
        self.assertEqual(client.calls, [])

    async def test_judge_missing_facts_or_using_gold_as_context_is_rejected(self):
        row = self.plan["rows"][0]
        judgment = assessment(row)
        judgment["required_facts"].pop()
        with self.assertRaises(ValueError):
            validate_judgment(judgment, row)
        judgment = assessment(row)
        judgment["answer_claims"][0]["context_evidence"] = "Not in selected context"
        with self.assertRaises(ValueError):
            validate_judgment(judgment, row)

    async def test_conditional_correctness_can_differ_from_faithfulness(self):
        row = self.plan["rows"][0]
        judgment = assessment(row)
        judgment["required_facts"][0].update(correct=False, answer_evidence="", context_available=False)
        metrics = validate_judgment(judgment, row)
        self.assertEqual(metrics["faithfulness"], 1.)
        self.assertLess(metrics["answer_correctness"], 1.)
        self.assertEqual(metrics["missing_context_facts"], ["full_refund"])

    async def test_refusal_without_claims_has_no_vacuous_faithfulness_or_precision(self):
        row = copy.deepcopy(self.plan["rows"][0])
        row.update(expected_refusal=True, context="", passages=[])
        metrics = validate_judgment(assessment(row), row)
        self.assertIsNone(metrics["faithfulness"])
        self.assertIsNone(metrics["context_precision"])
        self.assertEqual(metrics["refusal_correctness"], 1.)

    async def test_usage_includes_cache_billing_without_double_counting(self):
        usage = {"input_tokens": 100, "output_tokens": 50, "cache_read_input_tokens": 30,
                 "cache_creation_input_tokens": 20, "cache_creation": {"ephemeral_1h_input_tokens": 5}}
        self.assertAlmostEqual(usage_cost(usage), (300 + 750 + 9 + 15 * 3.75 + 5 * 6) / 1_000_000)


class QualityCliTests(unittest.TestCase):
    def test_evaluate_requires_explicit_approved_cost_limit_before_client_creation(self):
        with patch("sys.argv", ["compare", "--evaluate-plan", "unused.json", "--output", "run.json"]), patch("sys.stderr"):
            with self.assertRaises(SystemExit) as raised:
                main()
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
