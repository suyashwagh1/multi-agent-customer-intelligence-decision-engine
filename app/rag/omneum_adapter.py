import math
import sys
from datetime import datetime, timezone

from omneum import (
    Claim,
    DependencyEstimatorConfig,
    Observation,
    OmneumClientConfig,
    Source,
    open_stdio_client,
)
from omneum.context_selection import claim_id
from omneum.mcp import StdioServerParameters

from app.rag.policy_identity import POLICY_SCOPE, policy_source_id


ESTIMATOR = DependencyEstimatorConfig(
    upstream_weight=0.25,
    citation_weight=0.20,
    assertion_lineage_weight=0.20,
    ownership_weight=0.10,
    temporal_weight=0.10,
    graph_weight=0.15,
    temporal_window_seconds=172800.0,
)


def normalize_reranker_score(score: float) -> float:
    """Convert a reranker score into a bounded relevance weight."""
    if not math.isfinite(score):
        raise ValueError("Reranker score must be finite.")

    if score >= 0:
        return 1.0 / (1.0 + math.exp(-score))

    exp_score = math.exp(score)
    return exp_score / (1.0 + exp_score)


def map_policy_candidates(candidates):
    """Map original sections without inferring facts or independent publishers.

    Each claim describes a section's text, rather than an extracted policy fact.
    Sections in one file share their source; no lineage or dates are invented.
    """
    observations, chunks, relevance = [], [], {}
    observed_at = datetime.now(timezone.utc)
    for candidate in candidates:
        identifier = str(candidate["chunk_id"])
        source = Source("internal_resource", policy_source_id(candidate["doc_filename"]))
        claim = Claim(
            str(POLICY_SCOPE),
            source.identifier,
            candidate["section_title"],
            candidate["content"],
        )
        observation_id = f"policy-chunk-{identifier}"
        observations.append(Observation(
            observation_id=observation_id,
            source=source,
            claim=claim,
            observed_at=observed_at,
        ))
        chunks.append({
            "chunk_id": identifier,
            "raw_text": (
                f"SOURCE: {candidate['doc_title']} -- {candidate['section_title']}\n"
                f"CONTENT: {candidate['content']}"
            ),
            "source": source,
            "observation_ids": [observation_id],
            "claim_ids": [claim_id(claim)],
        })
        relevance[identifier] = candidate["rerank_score"]
    return observations, chunks, relevance


async def prepare_policy_context(query, candidates, token_budget=256):
    observations, chunks, relevance = map_policy_candidates(candidates)
    config = OmneumClientConfig.from_local_deployment()
    server = StdioServerParameters(command=sys.executable, args=["-m", "omneum.server"])
    return await select_policy_context(
        query, observations, chunks, relevance, config, server, token_budget,
    )


async def select_policy_context(
    query,
    observations,
    chunks,
    relevance,
    config,
    server,
    token_budget=256,
):
    """Select policy evidence using Omneum and existing reranker scores."""

    diagnostics = {}

    async with open_stdio_client(
        config,
        server,
        local_persistence=None,
    ) as client:
        prepared = await client.prepare_context(
            observations,
            chunks,
            estimator=ESTIMATOR,
            token_budget=token_budget,
            strategy="coverage_support_density",
            user_query=query,
            chunk_relevance={
                k: normalize_reranker_score(v)
                for k, v in relevance.items()
            },
            relevance_score_type="normalized",
            complementary_evidence=True,
            token_cost_exponent=1.0,
            include_dependencies=True,
            query_diagnostics=diagnostics,
        )

    return prepared, diagnostics
