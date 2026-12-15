"""Compare retrieved policy contexts without generation or paid inference.

Both selectors receive the same candidate pool. Output records context and
refusals for manual review; it does not estimate answer quality or faithfulness.
"""

import argparse
import asyncio
import json
import re
from importlib.metadata import version
from pathlib import Path

from app.rag.hybrid_retriever import CONFIDENCE_THRESHOLD, retrieve_candidates

EVAL_PATH = Path(__file__).with_name("test_conversations.json")


def approximate_tokens(text):
    # Match Omneum's default word/punctuation counter, without requiring its SDK
    # for reading results or running harness unit tests.
    return len(re.findall(r"\w+|[^\w\s]", text))


def evaluation_error_codes(error):
    if isinstance(error, BaseExceptionGroup):
        return [code for child in error.exceptions for code in evaluation_error_codes(child)]
    code = getattr(error, "omneum_code", None)
    return [] if code is None else [code]


async def compare_case(case, *, token_budget=256, prepare=None):
    candidates = retrieve_candidates(case["query"])
    confident = [c for c in candidates if c["rerank_score"] >= CONFIDENCE_THRESHOLD]
    best = candidates[0] if candidates else None
    hybrid_refused = best is None or best["rerank_score"] < CONFIDENCE_THRESHOLD
    hybrid_context = "" if hybrid_refused else (
        f"SOURCE: {best['doc_title']} -- {best['section_title']}\n"
        f"CONTENT: {best['content']}\n"
        f"(retrieval confidence score: {best['rerank_score']:.2f})"
    )
    result = {
        "id": case["id"], "category": case["category"], "query": case["query"],
        "expected_refusal": case["category"] == "policy_refusal",
        "candidates": [
            {"chunk_id": str(c["chunk_id"]), "source": c["doc_filename"],
             "section": c["section_title"], "rerank_score": c["rerank_score"]}
            for c in candidates
        ],
        "hybrid": {
            "status": "refused" if hybrid_refused else "selected",
            "chunk_ids": [] if hybrid_refused else [str(best["chunk_id"])],
            "context": hybrid_context,
            "approximate_tokens": approximate_tokens(hybrid_context),
        },
    }
    if not confident:
        result["omneum"] = {"status": "refused", "chunk_ids": [], "context": "", "approximate_tokens": 0}
        return result
    try:
        if prepare is None:
            from app.rag.omneum_adapter import prepare_policy_context

            prepare = prepare_policy_context
        prepared, _ = await prepare(case["query"], confident, token_budget=token_budget)
        selected = prepared["packed_chunk_ids"]
        context = prepared["context"]
        refused = not selected or not context.strip()
        result["omneum"] = {
            "status": "refused" if refused else "selected",
            "chunk_ids": [] if refused else selected,
            "context": "" if refused else context,
            "approximate_tokens": 0 if refused else approximate_tokens(context),
        }
    except Exception as error:
        # Infrastructure failures must not be reported as successful refusals.
        result["omneum"] = {
            "status": "error", "error_type": type(error).__name__,
            "error_codes": evaluation_error_codes(error),
        }
    return result


async def run_comparison(cases, token_budget):
    return [
        await compare_case(case, token_budget=token_budget)
        for case in cases if case["category"].startswith("policy")
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=EVAL_PATH)
    parser.add_argument("--token-budget", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.token_budget < 0:
        parser.error("--token-budget must be nonnegative")
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    results = asyncio.run(run_comparison(cases, args.token_budget))
    report = {
        "omneum_version": version("omneum"),
        "token_budget": args.token_budget,
        "notes": (
            "Retrieval-only comparison; no generated answers or quality scores. "
            "Hybrid retains its original single-section behavior without a token budget. "
            "Omneum receives the same ranked pool, confidence-filtered, with the requested budget. "
            "Timing is omitted because model warm-up and evaluator startup differ."
        ),
        "results": results,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for result in results:
        print(f"{result['id']}: hybrid={result['hybrid']['status']}, omneum={result['omneum']['status']}")
    print(f"Contexts written to {args.output}")
    if any(result["omneum"]["status"] == "error" for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
