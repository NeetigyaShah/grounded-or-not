# Grounded or Not

Can every important sentence in a support answer prove itself from the policy document?

Give the checker an English policy and a support answer in plain text or Markdown. It reviews each claim, explains its verdict, and points to the exact policy lines it used. The demo includes electronics terms, an iPhone warranty, account recovery, and refunds.

- [Usage guide](docs/usage.md) for CLI options, Python integration, the report format, and troubleshooting.
- [Architecture](docs/architecture.md) for how the checker finds evidence, makes decisions, and handles uncertainty.

## Run the demo

Use Python 3.12 or later and an x64 CPU. The setup downloads packages and about 115 MiB of model files. After setup, the demo and ordinary checks run locally without an API key.

```text
git clone https://github.com/NeetigyaShah/grounded-or-not.git
cd grounded-or-not
```

On Windows PowerShell, invoke the virtual environment’s Python directly.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m policy_checker --setup
.\.venv\Scripts\python.exe -m policy_checker --demo
```

If `py` is unavailable, use `python -m venv .venv` with Python 3.12 or later. In a Bash or Zsh shell, use these commands.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m policy_checker --setup
.venv/bin/python -m policy_checker --demo
```

The demo reports the claim, the missing condition, and its source line together.

```text
2. PARTIALLY SUPPORTED | The hub may be installed outdoors.
   The governing qualifier is missing: only if an IP65 enclosure is used.
   Policy line 8 [Installation] | The hub may be installed outdoors only if an IP65 enclosure is used.
```

## Check your own policy

Save the policy and answer as UTF-8 text files. In the examples below, `python` means the same virtual-environment interpreter you used for setup.

```text
python -m policy_checker --reference policy.txt --answer answer.txt
```

Add `--json` to consume the results in another program, or call `check_answer(reference_text, answer_text)` from Python. The report contains verbatim evidence, character offsets, line numbers, and an answer-level gate. [Usage and output](docs/usage.md)

## How it works

1. Split the answer into claims and keep policy passages with their headings and nearby qualifications.
2. Use BM25 to find shared terms and MiniLM to find passages with similar meaning. Combine their ranks for each claim.
3. Ask DeBERTa whether each shortlisted passage implies the claim. Check exact details, permission wording, and missing conditions in code.
4. Cite the passages used for the verdict. Optionally ask Jev to review a borderline claim with eligible evidence.

[Architecture and decision rules](docs/architecture.md) · [Optional hosted review](docs/usage.md#optional-hosted-review)

## Evaluation

```text
python -m unittest discover -s tests -v
```

Seven tests cover exact details, source spans, the hosted response contract using mocks, and the actual local models. Run `--setup` before testing to include the local model test. The bundled offline demo agreed with 17 of 20 manually written expected verdicts across eight cases. [Example inputs and expected verdicts](examples/cases.json)

| Policy | What the checker found |
| --- | --- |
| Steam refunds | It caught the missing playtime condition and the change from 14 to 30 days. |
| Mozilla VPN | It distinguished the money-back guarantee from card processing time. It marked a valid, broadly reworded guarantee as unsupported. |
| Apple iPhone warranty | It supported the factory-defect paraphrase and contradicted the liquid-damage claim. It sent the overnight replacement promise to review. |
| GitHub account recovery | It supported the single-use recovery code paraphrase and contradicted the claim that old codes keep working. It sent the unsupported ownership-proof claim to review. |
| Example device terms | It separated local and cloud sensor limits and caught the missing IP65 enclosure condition. |

The public-policy fixtures use short summaries. Their citations refer to the bundled text. [Steam](https://store.steampowered.com/steam_refunds/) · [Mozilla VPN](https://support.mozilla.org/en-US/kb/how-do-i-request-refund-mozilla-vpn) · [Apple U.S. limited warranty](https://www.apple.com/legal/warranty/products/ios-warranty-document-us.html) · [GitHub recovery methods](https://docs.github.com/en/authentication/securing-your-account-with-two-factor-authentication-2fa/configuring-two-factor-authentication-recovery-methods)

With more time, I’d build a larger set of human-labeled claims with exact evidence spans. I’d use it to see which errors come from retrieval and which come from reading the right evidence incorrectly, then measure whether Jev resolves borderline cases without increasing false support.
