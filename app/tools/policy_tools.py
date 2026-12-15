import asyncio
import logging
import os

from langchain_core.tools import tool

from app.rag.hybrid_retriever import CONFIDENCE_THRESHOLD, retrieve, retrieve_candidates

logger = logging.getLogger(__name__)

NO_MATCH = (
    "NO_CONFIDENT_MATCH: No policy section was found with sufficient "
    "confidence to answer this question. Do not guess -- escalate this "
    "to a human agent instead."
)


def _retrieve_prepared_policy(query):
    candidates = [
        chunk for chunk in retrieve_candidates(query)
        if chunk["rerank_score"] >= CONFIDENCE_THRESHOLD
    ]
    if not candidates:
        return NO_MATCH

    try:
        from app.rag.omneum_adapter import prepare_policy_context

        budget = int(os.environ.get("POLICY_CONTEXT_TOKEN_BUDGET", "256"))
        prepared, _diagnostics = asyncio.run(
            prepare_policy_context(query, candidates, token_budget=budget)
        )
        if not prepared["packed_chunk_ids"] or not prepared["context"].strip():
            return NO_MATCH
        return prepared["context"]
    except Exception:
        logger.exception("Omneum policy context preparation failed")
        return NO_MATCH


@tool
def retrieve_policy(query: str) -> str:
    """Search company policy documents for the answer to a policy question.

    Use this for any question about refund eligibility, return windows,
    shipping SLAs, retention discount rules, or escalation criteria.
    Returns the most relevant policy section with its source, or
    indicates no confident match was found -- in that case, do not
    answer from your own knowledge, escalate instead.
    """
    if os.environ.get("POLICY_CONTEXT_BACKEND", "hybrid") == "omneum":
        return _retrieve_prepared_policy(query)

    chunk, score = retrieve(query)

    if chunk is None:
        return NO_MATCH

    return (
        f"SOURCE: {chunk['doc_title']} -- {chunk['section_title']}\n"
        f"CONTENT: {chunk['content']}\n"
        f"(retrieval confidence score: {score:.2f})"
    )
