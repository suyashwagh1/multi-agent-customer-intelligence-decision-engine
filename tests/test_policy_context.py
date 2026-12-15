import math
import subprocess
import sys
import unittest
from collections import Counter
from unittest.mock import AsyncMock, patch

import numpy as np
from pgvector import Vector

from app.rag.hybrid_retriever import _load_all_chunks
from app.rag.chunker import POLICIES_DIR, chunk_all_policies
from app.rag.omneum_adapter import map_policy_candidates, normalize_reranker_score
from app.rag.policy_identity import policy_source_id
from app.tools.policy_tools import NO_MATCH, retrieve_policy


def candidate(identifier=1, filename="refund_policy.md", score=2.0):
    return {
        "chunk_id": identifier, "doc_filename": filename,
        "doc_title": "Refund Policy", "section_title": f"Section {identifier}",
        "content": f"Original section {identifier}.", "rerank_score": score,
    }


class PolicyContextTests(unittest.TestCase):
    def test_all_28_policy_sections_are_mapped_losslessly(self):
        policies = chunk_all_policies()
        self.assertEqual(Counter(c["doc_filename"] for c in policies), {
            "refund_policy.md": 8, "return_policy.md": 5, "shipping_sla.md": 6,
            "retention_policy.md": 5, "escalation_rules.md": 4,
        })
        headings = {
            (path.name, line[3:].strip())
            for path in POLICIES_DIR.glob("*.md")
            for line in path.read_text().splitlines() if line.startswith("## ")
        }
        self.assertEqual({(c["doc_filename"], c["section_title"]) for c in policies}, headings)
        candidates = [dict(c, chunk_id=i, rerank_score=1.) for i, c in enumerate(policies, 1)]
        observations, chunks, relevance = map_policy_candidates(candidates)
        self.assertEqual(len(chunks), 28)
        self.assertEqual(len({o.observation_id for o in observations}), 28)
        self.assertEqual(len({c["claim_ids"][0] for c in chunks}), 28)
        self.assertEqual(len({o.source for o in observations}), 5)
        for original, observation, chunk in zip(candidates, observations, chunks):
            self.assertEqual(observation.claim.value, original["content"])
            self.assertEqual(chunk["raw_text"], (
                f"SOURCE: {original['doc_title']} -- {original['section_title']}\n"
                f"CONTENT: {original['content']}"
            ))
            self.assertEqual(chunk["source"], observation.source)
            self.assertEqual(relevance[chunk["chunk_id"]], 1.)

    def test_default_backend_works_without_importing_omneum(self):
        script = '''
import importlib.abc
import sys
class BlockOmneum(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "omneum" or fullname.startswith("omneum."):
            raise AssertionError("default backend tried to import Omneum")
sys.meta_path.insert(0, BlockOmneum())
from unittest.mock import patch
from app.tools.policy_tools import retrieve_policy, NO_MATCH
import os
os.environ.pop("POLICY_CONTEXT_BACKEND", None)
with patch("app.tools.policy_tools.retrieve", return_value=(None, -1.)):
    assert retrieve_policy.invoke({"query": "bitcoin?"}) == NO_MATCH
assert "omneum" not in sys.modules
'''
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    @patch("app.rag.hybrid_retriever.register_vector")
    @patch("app.rag.hybrid_retriever.psycopg.connect")
    def test_database_vectors_support_both_pgvector_representations(self, connect, register):
        cursor = connect.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
        for embedding in (Vector([1, 2, 3]), np.array([1, 2, 3])):
            cursor.fetchall.return_value = [(1, "Refund Policy", "Window", "Text", embedding, "refund_policy.md")]
            chunk = _load_all_chunks()[0]
            np.testing.assert_array_equal(chunk["embedding"], [1, 2, 3])
            self.assertEqual(chunk["doc_filename"], "refund_policy.md")

    def test_mapping_preserves_text_and_document_provenance(self):
        observations, chunks, relevance = map_policy_candidates([
            candidate(), candidate(2), candidate(3, "return_policy.md"),
        ])
        self.assertEqual(observations[0].source, observations[1].source)
        self.assertNotEqual(observations[0].source, observations[2].source)
        self.assertEqual(observations[0].source.identifier, policy_source_id("refund_policy.md"))
        self.assertIsNone(observations[0].source_modified_at)
        self.assertIsNone(observations[0].upstream_sources)
        self.assertEqual(observations[0].claim.value, "Original section 1.")
        self.assertIn("SOURCE: Refund Policy -- Section 1", chunks[0]["raw_text"])
        self.assertEqual(chunks[0]["observation_ids"], [observations[0].observation_id])
        self.assertEqual(set(relevance), {chunk["chunk_id"] for chunk in chunks})

    def test_normalization_handles_extremes_and_rejects_nonfinite(self):
        self.assertEqual(normalize_reranker_score(-1000), 0)
        self.assertEqual(normalize_reranker_score(1000), 1)
        self.assertEqual(normalize_reranker_score(0), 0.5)
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                normalize_reranker_score(value)

    @patch.dict("os.environ", {"POLICY_CONTEXT_BACKEND": "hybrid"})
    @patch("app.tools.policy_tools.retrieve", return_value=(candidate(), 2.0))
    def test_existing_backend_keeps_output(self, retrieve):
        result = retrieve_policy.invoke({"query": "refund?"})
        self.assertEqual(result, (
            "SOURCE: Refund Policy -- Section 1\n"
            "CONTENT: Original section 1.\n"
            "(retrieval confidence score: 2.00)"
        ))

    @patch.dict("os.environ", {"POLICY_CONTEXT_BACKEND": "omneum"})
    @patch("app.rag.omneum_adapter.prepare_policy_context", new_callable=AsyncMock)
    @patch("app.tools.policy_tools.retrieve_candidates")
    def test_confidence_gate_precedes_selection(self, retrieve, prepare):
        retrieve.return_value = [candidate(score=-1)]
        self.assertEqual(retrieve_policy.invoke({"query": "bitcoin?"}), NO_MATCH)
        prepare.assert_not_called()

    @patch.dict("os.environ", {"POLICY_CONTEXT_BACKEND": "omneum", "POLICY_CONTEXT_TOKEN_BUDGET": "128"})
    @patch("app.rag.omneum_adapter.prepare_policy_context", new_callable=AsyncMock)
    @patch("app.tools.policy_tools.retrieve_candidates")
    def test_only_prepared_context_reaches_agent(self, retrieve, prepare):
        retrieve.return_value = [candidate(), candidate(2, score=-1)]
        prepare.return_value = ({"packed_chunk_ids": ["1"], "context": "Selected source and text"}, {"private": "diagnostics"})
        self.assertEqual(retrieve_policy.invoke({"query": "refund?"}), "Selected source and text")
        prepare.assert_awaited_once_with("refund?", [candidate()], token_budget=128)

    @patch.dict("os.environ", {"POLICY_CONTEXT_BACKEND": "omneum"})
    @patch("app.rag.omneum_adapter.prepare_policy_context", new_callable=AsyncMock)
    @patch("app.tools.policy_tools.retrieve_candidates", return_value=[candidate()])
    def test_empty_selection_and_failure_refuse(self, retrieve, prepare):
        prepare.return_value = ({"packed_chunk_ids": [], "context": ""}, {})
        self.assertEqual(retrieve_policy.invoke({"query": "refund?"}), NO_MATCH)
        prepare.side_effect = RuntimeError("unavailable")
        with self.assertLogs("app.tools.policy_tools", level="ERROR"):
            self.assertEqual(retrieve_policy.invoke({"query": "refund?"}), NO_MATCH)


if __name__ == "__main__":
    unittest.main()
