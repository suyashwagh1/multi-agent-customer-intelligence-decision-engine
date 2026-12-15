import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from eval.compare_policy_backends import EVAL_PATH, compare_case, evaluation_error_codes, main, run_comparison


def candidate(identifier, score):
    return {"chunk_id": identifier, "doc_filename": "refund_policy.md",
            "doc_title": "Refund Policy", "section_title": "Window",
            "content": "Original policy text.", "rerank_score": score}


class ComparisonTests(unittest.IsolatedAsyncioTestCase):
    @patch("eval.compare_policy_backends.retrieve_candidates")
    async def test_same_pool_and_confidence_gate(self, retrieve):
        candidates = [candidate(1, 2.), candidate(2, -1.)]
        retrieve.return_value = candidates
        prepare = AsyncMock(return_value=({"packed_chunk_ids": ["1"], "context": "Selected policy"}, {}))
        case = {"id": "sample", "category": "policy_grounded", "query": "refund?"}
        result = await compare_case(case, token_budget=100, prepare=prepare)
        retrieve.assert_called_once_with("refund?")
        prepare.assert_awaited_once_with("refund?", candidates[:1], token_budget=100)
        self.assertEqual(result["hybrid"]["chunk_ids"], ["1"])
        self.assertIn("retrieval confidence score: 2.00", result["hybrid"]["context"])
        self.assertEqual(result["omneum"]["context"], "Selected policy")

    @patch("eval.compare_policy_backends.retrieve_candidates", return_value=[candidate(1, -1.)])
    async def test_refusal_skips_evaluator(self, retrieve):
        prepare = AsyncMock()
        case = {"id": "refusal", "category": "policy_refusal", "query": "bitcoin?"}
        result = await compare_case(case, prepare=prepare)
        self.assertTrue(result["expected_refusal"])
        self.assertEqual(result["hybrid"]["status"], "refused")
        self.assertEqual(result["omneum"]["status"], "refused")
        prepare.assert_not_called()

    @patch("eval.compare_policy_backends.retrieve_candidates", return_value=[candidate(1, 2.)])
    async def test_failure_is_reported_as_error_not_correct_refusal(self, retrieve):
        prepare = AsyncMock(side_effect=RuntimeError("no daemon"))
        result = await compare_case({"id": "case", "category": "policy_grounded", "query": "refund?"}, prepare=prepare)
        self.assertEqual(result["omneum"]["status"], "error")

    @patch("eval.compare_policy_backends.compare_case", new_callable=AsyncMock)
    async def test_uses_existing_four_policy_questions(self, compare):
        cases = json.loads(EVAL_PATH.read_text())
        await run_comparison(cases, 256)
        self.assertEqual([call.args[0]["id"] for call in compare.await_args_list], ["eval-01", "eval-02", "eval-03", "eval-10"])


class ComparisonCommandTests(unittest.TestCase):
    def test_nested_sdk_error_codes_are_reported(self):
        from omneum import EvaluationRejectedError

        error = ExceptionGroup("session", [ExceptionGroup("transport", [EvaluationRejectedError("server_busy")])])
        self.assertEqual(evaluation_error_codes(error), ["server_busy"])

    @patch("eval.compare_policy_backends.run_comparison", new_callable=AsyncMock)
    def test_cli_writes_report_and_exits_nonzero_on_evaluator_error(self, run):
        run.return_value = [{"id": "case", "hybrid": {"status": "selected"}, "relevance_only": {"status": "selected"}, "omneum": {"status": "error"}}]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "comparison.json"
            with patch("sys.argv", ["compare", "--output", str(output)]), patch("builtins.print"):
                with self.assertRaises(SystemExit) as raised:
                    main()
            self.assertEqual(raised.exception.code, 1)
            report = json.loads(output.read_text())
            self.assertEqual(report["token_budget"], 256)
            self.assertEqual(report["results"][0]["omneum"]["status"], "error")


if __name__ == "__main__":
    unittest.main()
