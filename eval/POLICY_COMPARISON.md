# Policy comparison protocol

The existing four `policy_*` questions in `test_conversations.json` are used
unchanged. The retrieval-only command remains available and never calls Claude.
Downstream evaluation has separate preparation and execution phases so its
contexts, scoring rubric, and costs can be reviewed before spending money.

## Prepare without paid inference

After the normal database, model, and Omneum setup:

```sh
python -m eval.compare_policy_backends --prepare-quality --budgets 128 256 --output /tmp/policy-quality-plan.json
```

This performs one retrieval per question and freezes the candidate pool, scores,
passages, corpus fingerprint, rubric, model settings, prompts, and cost estimate.
It writes a JSON plan and a Markdown summary. It does not create an Anthropic
client or call an inference or token-counting API. Use `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1` if the local retrieval models are already cached.

The three arms are:

| Arm | Context selection | Budget |
|---|---|---|
| hybrid | Original highest-scoring section and original tool formatting | Unbudgeted reference, generated once per question |
| relevance_only | Greedy descending cross-encoder score, skip sections that do not fit, never truncate | 128 and 256 |
| omneum | Existing adapter and its original policy-section mapping | 128 and 256 |

All arms use the same candidate pool and confidence gate. Both packing arms use
the same full-section rendering and Omneum's word/punctuation token proxy,
including section labels and separators. These are matched **proxy** budgets,
not a claim that each context has exactly 128 or 256 Claude tokens. Selected
Claude input/output usage is measured from provider responses, separately from
these context estimates. The unbudgeted top-one baseline is not an equal-budget
competitor. Changing a budget does not rerun retrieval.

No parameter tuning is performed using the observed answers. Contexts can differ
at lower budgets; more context or a different selection alone is not evidence of
better answers. The original adapter maps sections, not extracted atomic policy
facts, and does not claim independent corroboration across policy documents.

## Approve and execute

Review the plan and its `cost_estimate` before authorizing paid inference. Then:

```sh
python -m eval.compare_policy_backends --evaluate-plan /tmp/policy-quality-plan.json --approved-max-cost-usd 2.00 --output /tmp/policy-quality-run.json
```

The limit above is an example, not approval to run it. Execution requires an
explicit positive limit that covers the plan estimate. Input plans are
fingerprinted and may not be edited; runs cannot overwrite an existing result
or their input plan. The model and prompts must match the reviewed configuration.

Every arm uses `claude-sonnet-4-6`, temperature 0, disabled thinking, the same
generation instructions, and a 384-token output limit. Only the selected context
changes. Unlike Sonnet 5 (the app's current default), Sonnet 4.6 accepts an
explicit temperature. This evaluation does not change the app's model settings.
Gold references and required conditions are withheld from generation.

One blind Claude judge call follows each generated answer, using the same fixed
model and temperature, with a 2,048-token limit. It sees the question, answer,
selected context, selected passages, authoritative policy excerpts, and a fixed
rubric; it does not see the selector name or budget. This is model-assisted
evaluation, not a human-validated benchmark. Temperature 0 does not guarantee
bit-for-bit repeatability. The four-question sample cannot establish a general
quality improvement.

## Scores and outputs

The JSON retains each answer, judge output and evidence, original context,
selected section IDs, failure stage, and raw Claude `usage` fields. Markdown
shows per-question and per-arm aggregate scores and a final-sale condition
breakdown. Aggregate metrics include denominators. Paired aggregates only compare
questions for which all three arms at that budget were scored successfully.

| Metric | Definition |
|---|---|
| Answer correctness | Fraction of rubric conditions correctly stated, including their qualifications. Missing or misstated conditions score false. This is required-fact coverage; unsupported extra claims are assessed under faithfulness. |
| Faithfulness | Supported atomic policy claims / all policy claims in the answer, using only the selected context. A fact known from the gold reference but absent from context is not supported. Undefined when the answer has no factual policy claims. |
| Context precision | Relevant selected passages / all selected passages. A passage is relevant if it helps answer the question or its applicable conditions. Undefined for empty context. |
| Refusal correctness | Whether the generated answer's refusal matches the question's expected refusal. Bitcoin should refuse; the other three questions should be answered. |
| Claude usage | Actual response input, output, cache creation, and cache read tokens, separated into generation and judging. Judging cost is not counted as answer-generation cost. |

Judge output must cover all required facts and all selected passages exactly
once. Positive correctness/support checks require evidence, and supported claim
quotes must occur in the selected text. Missing or malformed judge output is an
evaluation failure, never a zero-quality answer or an assumed correct refusal.

The final-sale question has five separate required conditions: final-sale damage
eligibility, a full refund under the damage exception, reporting within 45 days
of delivery, photo evidence that **may** be requested, and no return shipment
**only if** damage is visually confirmed. Its reference includes both the
final-sale and damaged/defective sections. This prevents a short answer about
eligibility alone from receiving full correctness credit. Judge checks also
distinguish conditions missing from context from conditions available in context
but omitted by generation. Raw answers and evidence should be inspected when
interpreting these scores.

## Failures and spending

- No confident candidate on an answerable question is a retrieval failure. No
  match on Bitcoin is the expected retrieval outcome. Both still receive a
  generation call so actual refusal behavior is measured.
- Empty packing despite confident candidates is a budget failure. Missing policy
  conditions in selected context are reported separately from generation omissions.
- Database, evaluator (including `server_busy`), provider, malformed response,
  and truncation failures are recorded separately from retrieval misses. Failed
  or unscored rows are excluded with explicit counts, and cannot improve paired
  comparisons by silently reducing a denominator.
- Usage and results are checkpointed after every successful API response, even
  if output is truncated or later judging fails. There are no automatic retries.
  A provider exception or missing usage stops the run and marks billing uncertain:
  the provider may have billed a request whose usage was not returned. Recorded
  cost is then a lower bound, not a final bill. Reruns require a new reviewed run
  and output path; completed requests are not silently repeated.
- Local estimates use UTF-8 input bytes plus framing reserves and output limits,
  with a conservative allowance for unknown generated text. They are estimates,
  not a billing guarantee. The runner checks the remaining approved amount before
  each request and records response-based cost. No prompt caching is requested.

The pinned evaluation pricing is $3 per million input tokens and $15 per million
output tokens for Sonnet 4.6, with cache usage priced separately if returned.
Pricing was checked on December 15, 2026 against
[Anthropic's pricing documentation](https://platform.claude.com/docs/en/about-claude/pricing).
Verify pricing before reusing a saved estimate at a later date. The public
[Sonnet 5 documentation](https://platform.claude.com/docs/en/models/sonnet-5/overview)
describes its temperature restriction.

Offline tests use fake provider responses and do not spend API credits:

```sh
python -m unittest discover -s tests -v
```
