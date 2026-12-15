import unittest
from unittest.mock import patch

import numpy as np

from app.rag.hybrid_retriever import retrieve, retrieve_candidates


class HybridCompatibilityTests(unittest.TestCase):
    def chunks(self):
        return [
            {"chunk_id": i, "doc_title": "Refund Policy", "section_title": "Window",
             "doc_filename": "refund_policy.md", "content": f"Refund rules {i}",
             "embedding": np.array([1., float(i)])}
            for i in (1, 2, 3)
        ]

    @patch("app.rag.hybrid_retriever._get_reranker")
    @patch("app.rag.hybrid_retriever.embed_text", return_value=[1., 0.])
    @patch("app.rag.hybrid_retriever._load_all_chunks")
    def test_ranking_title_boost_and_first_tie_preserve_original_winner(self, load, embed, reranker):
        load.return_value = self.chunks()
        # Original np.argmax chooses the first tied maximum in database order.
        reranker.return_value.predict.return_value = [-2., 3., 3.]
        best, score = retrieve("refund window")
        self.assertEqual(best["chunk_id"], 2)
        self.assertEqual(score, 4.5)
        self.assertEqual(set(best), {"chunk_id", "doc_title", "section_title", "content", "embedding"})
        ranked = retrieve_candidates("refund window")
        self.assertEqual([c["chunk_id"] for c in ranked], [2, 3, 1])
        self.assertTrue(all(c["doc_filename"] == "refund_policy.md" for c in ranked))

    @patch("app.rag.hybrid_retriever.retrieve_candidates")
    def test_original_threshold_and_empty_results(self, candidates):
        candidates.return_value = []
        self.assertEqual(retrieve("question"), (None, None))
        candidates.return_value = [dict(self.chunks()[0], rerank_score=-0.01)]
        self.assertEqual(retrieve("question"), (None, -0.01))
        candidates.return_value[0]["rerank_score"] = 0.
        best, score = retrieve("question")
        self.assertEqual(best["chunk_id"], 1)
        self.assertEqual(score, 0.)


if __name__ == "__main__":
    unittest.main()
