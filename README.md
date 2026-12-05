# Grounded or Not

Can every important sentence in a support answer prove itself from the policy document?

Give the checker a policy and a support answer. Each sentence gets its own verdict, reason, and exact policy citation when evidence is available. The same checker works with the electronics, account recovery, and refund policies in the demo.

## Run the demo

Use Python 3.12+ on an x64 computer. From the repository root, set up the dependencies and models once while online.

```text
python -m pip install -r requirements.txt
python -m policy_checker --setup
```

The two quantized models and tokenizers use about 115 MiB of disk space. They run locally on CPU and are reused between checkouts. Set `POLICY_CHECKER_MODEL_DIR` or use `--model-dir` to place them elsewhere.

```text
python -m policy_checker --demo
```

This is an example of what the demo prints.

```text
2. PARTIALLY SUPPORTED | The hub may be installed outdoors.
   The governing qualifier is missing: only if an IP65 enclosure is used.
   Policy line 8 [Installation] | The hub may be installed outdoors only if an IP65 enclosure is used.
```

## Check your own policy

Save the policy and answer as UTF-8 plain text or Markdown. Add `--json` for a machine-readable report.

```text
python -m policy_checker --reference device-terms.txt --answer support-answer.txt
```

The checker can also verify a list of required facts. Pass `--required-facts facts.json`, where the file contains an array of factual sentences to check. It grounds each fact in the policy first, then checks whether the answer covers it. `--question` can record the context. Coverage requires a rubric because the question alone does not establish every required fact.

To integrate it into a support bot, call `check_answer(reference_text, answer_text, required_facts=None)` from `policy_checker`. Reports include the source document hash, one-based line numbers, zero-based `[start, end)` character offsets, verdict counts and an answer gate (`pass`, `review`, or `fail`). The CLI exits successfully when it produces a report.

## How a claim proves itself

1. **Extract.** Keep each answer sentence and its location. Preserve policy headings, list items, and nearby qualifications. Keep simple customer-facing instructions and commitments in the claims being checked.
2. **Retrieve.** Combine BM25 text matching with MiniLM semantic search. Shortlists are evidence candidates. A topical match alone earns no support.
3. **Judge.** Ask DeBERTa whether the policy passage, as the premise, implies the answer sentence, as the hypothesis. Use generic checks for values, dates, IDs, exact quotations, wording that strengthens a permission, and omitted conditions. A number in an unrelated rule cannot justify a claim about a different limit.
4. **Cite.** Show the policy text behind the decision. Clear contradiction, missing conditions, missing evidence, inconclusive evidence, and a possible retrieval gap are distinct outcomes. Conflicting evidence is sent to review. Treat the model score as an uncalibrated signal.

The checker uses three components. [DeBERTa NLI](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall) · [Quantized MiniLM](https://huggingface.co/Xenova/all-MiniLM-L6-v2) · [BM25](https://github.com/dorianbrown/rank_bm25)

## Evaluation

```text
python -m unittest discover -s tests -v
```

The demo checks 20 claims across eight cases. The reference files for the public policies are short summaries. The `expected` labels are the author’s judgments, and mismatches are shown in the demo.

| Policy | What the checker found |
| --- | --- |
| Steam refunds | The playtime condition was missing, and the claim that changed 14 days to 30 contradicted the same rule. |
| Mozilla VPN | The guarantee and card processing time were distinguished. A broader paraphrase of the guarantee still landed as unsupported. |
| Apple iPhone warranty | The factory-defect paraphrase was supported and the liquid-damage claim was contradicted. The overnight replacement promise went to review. |
| GitHub account recovery | The single-use code paraphrase was supported and the claim that old codes keep working was contradicted. The unsupported ownership-proof claim went to review. |
| Example device terms | The checker separated local and cloud sensor limits and caught the missing IP65 enclosure condition. |

The policy summaries draw on these public documents. [Steam](https://store.steampowered.com/steam_refunds/) · [Mozilla VPN](https://support.mozilla.org/en-US/kb/how-do-i-request-refund-mozilla-vpn) · [Apple U.S. limited warranty](https://www.apple.com/legal/warranty/products/ios-warranty-document-us.html) · [GitHub recovery methods](https://docs.github.com/en/authentication/securing-your-account-with-two-factor-authentication-2fa/configuring-two-factor-authentication-recovery-methods)

## Optional hosted review

The default checker stays offline after setup. To let TypeSafe Jev review an inconclusive local semantic judgment, provide `OPENROUTER_API_KEY` in your environment and run a file check with `--jev`.

```text
python -m policy_checker --reference policy.txt --answer answer.txt --jev
```

Jev runs after retrieval, local inference, and exact-detail checks. The hosted request sends one claim and up to two eligible policy passages. Jev 1.14 makes a typed decision for each passage: support, contradiction, or insufficient evidence. The checker cites the original passage and keeps the local review verdict when Jev is unsure, the passages disagree, or the service fails. A 0.90 decision threshold is a starting point for evaluation. [OpenRouter Decisions API and Jev](https://openrouter.ai/blog/insights/what-is-jev/)

As an alternative, `--openrouter-model MODEL_ID` uses a hosted chat model with structured outputs. Choose one hosted reviewer per run. [OpenRouter structured outputs](https://openrouter.ai/docs/guides/features/structured-outputs)

## What I’d change

I’d evaluate a larger evidence verifier on human-labeled examples, especially claims that need several sections, a model-specific exception, or a policy version. The current checker focuses on English text, keeps compound sentences together, and compares exact details conservatively. It may send a valid claim to review when it cannot prove the wording from the retrieved text.
