# Usage guide

[Back to the README](../README.md) · [Architecture](architecture.md)

Run commands from the repository root after [setting up Python and the local models](../README.md#run-the-demo). `python` in this guide means the virtual environment’s interpreter. In PowerShell you can use `.\.venv\Scripts\python.exe` directly. In Bash or Zsh you can use `.venv/bin/python`.

## Check a policy and answer

Save both inputs as UTF-8 plain text or Markdown without a byte order mark. Keep headings, exceptions, and line breaks in the policy. For a PDF or webpage, first extract the relevant text into a local file and check that qualifiers and lists survived the conversion. Citations point to the resulting text file.

For a first file check, create `answer.txt` with the following sentence.

```text
The hub may be installed outdoors.
```

Run the checker against the bundled policy.

```text
python -m policy_checker --reference examples/device-terms.txt --answer answer.txt
```

The result should be `partially_supported`, with a citation to line 8 under `Installation`. That line requires an IP65 enclosure for outdoor use. The answer gate is `fail` because the condition was omitted.

| Option | Purpose |
| --- | --- |
| `--setup` | Download and verify the pinned CPU model weights. Run separately before checking answers. |
| `--demo` | Run all bundled cases and show where the verdicts differ from the expected labels. |
| `--reference PATH --answer PATH` | Check a policy file against an answer file. Use both flags together. |
| `--json` | Print JSON for a file check or the demo. |
| `--required-facts PATH` | Read a JSON array of factual statements that the answer is expected to cover. |
| `--question TEXT` | Provide optional customer-question context for the coverage status message. |
| `--model-dir PATH` | Use a specific local model cache. Use the same directory for setup and any checks. |
| `--jev` | Enable TypeSafe Jev for eligible, locally inconclusive claims during a file check. |
| `--openrouter-model MODEL_ID` | Use a hosted chat model with structured outputs as the alternative reviewer. |
| `--help` | List CLI options. |

When a report is produced, the CLI exits with code `0`. Automation should read `answer_gate` from JSON to determine the outcome. Invalid arguments, unreadable files, and other handled setup errors exit with `2` and an error on standard error.

## Require specific facts

An answer can contain accurate claims and still leave out a required fact. To measure that, save a JSON array in `facts.json`. Phrase each item as a complete statement supported by the policy.

```json
[
  "The wall adapter provides 12 volts."
]
```

```text
python -m policy_checker --reference examples/device-terms.txt --answer answer.txt --required-facts facts.json --json
```

The example answer leaves out the adapter voltage. The report contains the required fact’s outcome and the policy passage used to ground it. Individual facts can be `covered`, `omitted`, or `not_evaluable`. Overall `coverage.status` is `covered`, `omissions_found`, or `not_evaluable`. When no facts are supplied, coverage is `not_evaluable`.

## Read the report

| Verdict | Meaning |
| --- | --- |
| `supported` | A policy passage was judged to establish the claim. |
| `partially_supported` | The main assertion is supported, but the answer drops a governing qualifier. |
| `contradicted` | A policy rule directly conflicts with the claim. |
| `unsupported` | The checker found related text, but it could not establish the claim. |
| `no_evidence` | Retrieval found no relevant policy passage. |
| `retrieval_gap` | Retrieval found only weak matches, or relevant text exceeded the verifier’s input limit. |
| `inconclusive` | Evidence and model signals are unclear or conflict. |
| `not_checkable` | The sentence is conversational framing or a question. |

`not_evaluable` also appears in the summary schema and is used for coverage and certain scope results. The `scope` field is a coarse signal about relevance to the supplied policy. `in_scope` means the checker attached evidence, `out_of_scope` accompanies `no_evidence`, and other cases can be `not_evaluable`. Evidence listed for an unsupported or inconclusive claim is the text the checker considered.

A file check returns one JSON report. The demo returns an array of reports and adds `case` and `expected` to each.

| Report field | Contents |
| --- | --- |
| `reference_sha256` | SHA-256 of the UTF-8 reference text supplied to the checker. |
| `claims` | Claim rows in answer order. Each row includes `claim`, `verdict`, `reason`, `evidence`, `scope`, `source`, and a nullable `model_score`. |
| `summary` | Count for each verdict label, including zero counts. |
| `coverage` | Coverage status and any evaluated required facts. |
| `answer_gate` | `pass`, `review`, or `fail` for the answer as a whole. |

Each `claim` and `evidence` span has `text`, `start`, `end`, `start_line`, and `end_line`. Character offsets are zero-based and end-exclusive. Line numbers are one-based and inclusive. Claim offsets refer to the answer, and evidence offsets refer to the policy. Each evidence span also has a `section`, which can be `null`.

Use `source` to see how a claim was decided. `exact-detail` identifies a deterministic rule, `local+condition` identifies a matched assertion with a missing qualifier, and `local-review` marks the kind of uncertainty eligible for hosted review. `jev` and `openrouter` indicate a hosted decision. `model_score`, when present, is the score from the model involved in the finding.

## Call the checker from Python

Run this example from the repository root after setup.

```python
from pathlib import Path

from policy_checker import check_answer

policy = Path('examples/device-terms.txt').read_text(encoding='utf-8')
report = check_answer(policy, 'The hub may be installed outdoors.')

claim = report['claims'][0]
evidence = claim['evidence'][0]
assert policy[evidence['start']:evidence['end']] == evidence['text']
print(claim['verdict'], report['answer_gate'])
```

`check_answer` also accepts `required_facts` as a list of strings and `model_dir` as a `Path`. In a support system, call it once the draft answer is available, then route the result using `answer_gate`. Inspect `claims` for the exact reason and source text.

## Optional hosted review

Hosted review uses your OpenRouter account. Set `OPENROUTER_API_KEY` in the environment or secret manager for the process, and choose either Jev or the hosted chat adapter. Ordinary file checks and the demo run offline. A hosted request can send an unresolved claim and up to two eligible policy passages to OpenRouter and its provider.

```text
python -m policy_checker --reference policy.txt --answer answer.txt --jev --json
```

A Jev decision used in the report has `source: "jev"`. If the checker has no eligible inconclusive claims, it sends no request. The adapter uses the current pinned Jev 1.14 decision backend. The test suite exercises the hosted contract with mocked responses. [OpenRouter Decisions API and Jev](https://openrouter.ai/blog/insights/what-is-jev/)

For the chat adapter, replace `--jev` with `--openrouter-model MODEL_ID` and select a model that supports structured outputs. [OpenRouter structured outputs](https://openrouter.ai/docs/guides/features/structured-outputs)

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `No module named policy_checker` | Run from the cloned repository root. |
| `No module named pysbd` or another missing package | Run `python -m pip install -r requirements.txt` with the same interpreter used for the check. |
| `Local models are missing` | Run `python -m policy_checker --setup` while online. The default cache is `~/.cache/grounded-or-not`. If using `POLICY_CHECKER_MODEL_DIR` or `--model-dir`, keep the cache location consistent. |
| Setup reports a timeout or download failure | Check access to Hugging Face and rerun `--setup`. It reuses downloaded model files and checks the model weight hashes. |
| Hosted review requests an API key | Set `OPENROUTER_API_KEY` for the current process or omit the hosted review flag for an offline run. |
| The live-model test is skipped | Run `--setup` in the default cache or set `POLICY_CHECKER_MODEL_DIR` so the test can find the models. |
