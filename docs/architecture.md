# Architecture

[Back to the README](../README.md) · [Usage and report format](usage.md)

The checker evaluates one sentence at a time against the supplied reference. Every citation comes from that reference and carries its original character and line positions. The checker preserves disagreements and missing proof so they can be reviewed individually.

```mermaid
flowchart TD
    P[Policy document] --> S[Passages with headings and source spans]
    A[Support answer] --> C[Claims with source spans]
    S --> B[BM25Plus and MiniLM retrieval]
    C --> B
    B --> N[DeBERTa entailment and exact-detail checks]
    N --> V[Local verdict]
    V -->|Eligible inconclusive claim with hosted review enabled| J[TypeSafe Jev or hosted chat model]
    V -->|Otherwise| R[Verdict, reason, and original evidence]
    J --> R
    R --> G[Answer gate and summary]
    F[Optional required facts] --> O[Policy grounding and answer coverage]
    P --> O
    A --> O
    O --> G
```

## 1. Preserve claims and source text

`Document` splits English prose with PySBD. Markdown headings and short headings ending in a colon supply section context. Paragraph and list boundaries guide segmentation. Normalization is used for comparison, while citations and claims retain the original text.

Policy evidence can be a single sentence or a short pair of adjacent sentences. When an adjacent sentence introduces a recognized exception, the checker keeps it with the main sentence in the candidate passage. Simple greetings, apologies, and questions get `not_checkable`. Instructions and commitments still go through the checker. Compound assertions stay together as one sentence.

[Segmentation and source spans](../policy_checker/evidence.py)

## 2. Find likely passages

| Component | Role |
| --- | --- |
| BM25Plus | Ranks passages by shared terms, with more weight for distinctive words. Useful for product identifiers and terms such as `IP65`. |
| MiniLM | Embeds the claim and passages, then ranks by cosine similarity. Useful when the words differ, as with “factory defect” and “manufacturing defect.” |
| Rank fusion | Adds `1 / (10 + rank)` from each list and keeps up to eight candidates for the claim. |

Model input combines the section heading and passage when a heading is available. A candidate is considered relevant if it shares at least two terms after stop-word filtering or reaches a cosine similarity of 0.36. An exact normalized match can proceed through local evaluation even without meeting those heuristics. Similarity ranks where the checker looks. Support comes from the next stage.

The `EvidenceIndex` is built in memory for each reference. The local model sessions are cached by model directory within the Python process. [Retrieval code](../policy_checker/evidence.py) · [Model loading](../policy_checker/models.py)

## 3. Decide what the passage proves

DeBERTa receives the policy passage as the **premise** and the answer claim as the **hypothesis**. Its three labels are entailment, contradiction, and neutral. In the main check, the model asks whether the passage implies the claim. A separate condition check can ask whether the answer’s condition implies the policy’s required condition.

Python checks specific details alongside the model. It compares recognized quantities, dates, identifiers, and literal quotations, and checks for simple changes in negation or permission. A deterministic value conflict requires aligned surrounding wording, so a sensor limit from a cloud plan does not decide a claim about a local plan.

For the claim “The hub may be installed outdoors,” the relevant passage adds “only if an IP65 enclosure is used.” The checker can verify the main assertion with the condition set aside, then flag the missing requirement and cite the full passage as `partially_supported`.

The starting cutoff is 0.79 for entailment and 0.83 for semantic contradiction, with at least a 0.20 lead over the other labels. Semantic contradiction also requires a cosine similarity of at least 0.60. Exact-detail conflicts follow their own checks. A clear conflict between shortlisted passages produces `inconclusive`. An oversized premise–claim pair that was truncated yields no score for that pair. If truncation leaves the checker without usable evidence for a stronger result, it can return `retrieval_gap`.

These thresholds describe the current implementation. The demo is a small set of cases, so treat `model_score` as an uncalibrated signal. [Verdict logic](../policy_checker/checker.py) · [Exact-detail checks](../policy_checker/constraints.py) · [DeBERTa model card](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall) · [MiniLM model card](https://huggingface.co/Xenova/all-MiniLM-L6-v2)

## 4. Review eligible uncertainty

Optional hosted review starts after the local verifier. Only locally inconclusive semantic judgments tagged `local-review` are eligible. The checker filters the available passages again for exact details, stronger permission wording, and policy qualifiers before sending a claim and up to two passages.

Jev 1.14 returns a typed choice for each passage. The checker accepts support or contradiction at a score of at least 0.90 when accepted decisions agree, and attaches the original source passage. The hosted chat-model adapter instead requests a literal quote and checks that it appears in the submitted passage. The local verdict is used if the hosted result is inconclusive, conflicting, malformed, or unavailable. [Hosted review code](../policy_checker/online.py) · [Jev Decisions API](https://openrouter.ai/blog/insights/what-is-jev/)

## 5. Check coverage and form an answer-level gate

Forward checking asks whether the policy supports what the answer says. With `--required-facts`, the checker also asks whether the answer contains what the reviewer explicitly requires. It first grounds each required fact in the policy, then checks the answer for that fact. Coverage uses the local checker. The question is optional context for the coverage status message, and the required-facts list provides the rubric.

The gate is `fail` when a claim is contradicted, unsupported, partly supported, or has no evidence, or when an explicit required fact is omitted. Otherwise, the gate is `review` for uncertain results, unevaluable supplied facts, or an answer with zero supported claims. The remaining reports get `pass`. The [usage guide](usage.md#read-the-report) defines each individual verdict and the JSON fields.

## Where to make a change

| Change | Start here |
| --- | --- |
| CLI flags, file input, and terminal output | [`policy_checker/__main__.py`](../policy_checker/__main__.py) |
| Sentence boundaries, passages, or rank fusion | [`policy_checker/evidence.py`](../policy_checker/evidence.py) |
| Numeric comparisons, negation, permission, or qualifiers | [`policy_checker/constraints.py`](../policy_checker/constraints.py) |
| Model versions, cache, and CPU inference | [`policy_checker/models.py`](../policy_checker/models.py) |
| Verdict rules, required facts, and gate | [`policy_checker/checker.py`](../policy_checker/checker.py) |
| Jev and hosted chat adapters | [`policy_checker/online.py`](../policy_checker/online.py) |
| Demo inputs and expected outcomes | [`examples/cases.json`](../examples/cases.json) and [`tests/test_checker.py`](../tests/test_checker.py) |

To extend the demo, add a policy file and a case with its expected sentence verdicts. For a model miss, preserve the expected verdict and explicitly record the current outcome under `known_misses` so a reviewer can see the gap. Use an attached condition, a different number in a different rule, or an ordinary paraphrase when testing a change to evidence selection.

## Current limits

Evaluation is based on the policy text supplied for that run. Multiple policy versions, exceptions spread across distant sections, difficult paraphrases, and compound assertions can require human review. The demo documents a genuine Mozilla VPN paraphrase that the local models did not verify. The hosted adapters have mocked tests for their response handling, and live accuracy remains to be measured.
