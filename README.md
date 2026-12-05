# Grounded or Not

From the repository root with Python 3.11 or newer, run this command.

```text
python -m policy_checker --demo
```

The checker asks which sentences in a support answer the policy supports. Each decision shows the claim, a reason, and the exact wording of any cited passage. The demo runs entirely offline with Python’s standard library.

```text
1. PARTIALLY SUPPORTED | You may request a refund within 30 days of purchase.
   The answer leaves out 'if the item is unused'.
   Policy line 1 | You may request a refund within 30 days of purchase if the item is unused.
```

## Try your own answer

Save the policy and the AI answer as UTF-8 text files. This command prints a report. Add `--json` for structured output.

```text
python -m policy_checker --reference policy.txt --answer answer.txt
```

Run the tests from the same directory.

```text
python -m unittest discover -s tests
```

In Python, import `check_answer` from `policy_checker` and call `check_answer(reference_text, answer_text)`. The result contains claim verdicts and summary counts. Each claim and evidence span uses zero-based character offsets `[start, end)` and one-based line numbers. `unsupported` rows may cite related wording or carry an empty evidence list. The CLI exits successfully when it produces a report, regardless of the verdicts. Invalid inputs produce an error and a nonzero exit code.

## How decisions work

The checker keeps sentences whole, including attached conditions, and compares normalized wording. It uses a small set of explicit rules for permission wording, negation, and timing. Timing comparisons require the same subject, action, unit, and trigger. Word overlap gives the reviewer a place to look when the checker cannot decide.

| Verdict | Meaning |
| --- | --- |
| `supported` | A policy passage makes the same statement with the same conditions. |
| `partially_supported` | The main statement matches, but the answer drops an attached condition. |
| `contradicted` | A matching rule states the opposite or gives an incompatible time bound. |
| `unsupported` | The checker could not establish the claim. The wording may be missing, ambiguous, or in conflict. |
| `not_checkable` | The sentence is a question or a recognizable greeting or expression of empathy. |

## What I checked

The demo includes [three original examples](examples/cases.json) with expected verdicts written before the checker was run. They cover a supported answer, an invented pickup benefit, and a mixed answer that leaves out an eligibility condition.

I also wrote answers against two public policies. The bundled references are short, attributed summaries frozen for the demo. The citations in the output quote those local reference files.

| Case | Expected | Actual |
| --- | --- | --- |
| Steam game refund within 14 days, with the playtime limit omitted | Partially supported | Partially supported |
| Steam standard refund window changed to 30 days, with the playtime limit intact | Contradicted | Contradicted |
| Mozilla VPN 30-day money-back guarantee | Supported | Supported |
| Mozilla VPN card refund claimed to take 30 business days | Contradicted | Contradicted |
| Mozilla VPN guarantee paraphrased as trying the service without risking what you paid | Supported | Unsupported |

Sources for the summaries are [Steam Refunds](https://store.steampowered.com/steam_refunds/) and [Mozilla VPN refund help](https://support.mozilla.org/en-US/kb/how-do-i-request-refund-mozilla-vpn).

## What I’d change

I’d test a local natural language inference model on the cases the rules leave unresolved, starting with the Mozilla paraphrase. Pass the policy passage as the premise and the answer claim as the hypothesis. Keep the exact passage visible and keep the deterministic checks for quantities and conditions. The current checker can also miss rules that depend on a heading, another paragraph, or a reference such as “this purchase.”

To try that follow-up in a separate Python environment, install the optional packages and save the DeBERTa cross-encoder while online. [Model card](https://huggingface.co/cross-encoder/nli-deberta-v3-base)

```text
python -m pip install sentence-transformers sentencepiece protobuf
python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/nli-deberta-v3-base', device='cpu').save_pretrained('hf-model/nli')"
```

After disconnecting, use the saved model in a separate Python experiment. `local_files_only=True` keeps loading local. Inspect the model’s label mapping when interpreting the prediction scores. [CrossEncoder documentation](https://www.sbert.net/docs/package_reference/cross_encoder/model.html)

```python
from sentence_transformers import CrossEncoder

model = CrossEncoder('hf-model/nli', device='cpu', local_files_only=True)
scores = model.predict([('The policy passage goes here.', 'The answer claim goes here.')])
```

The submitted demo and tests use the deterministic checker.
