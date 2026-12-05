import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from policy_checker import check_answer


ROOT = Path(__file__).resolve().parents[1]


class CheckerTests(unittest.TestCase):
    def test_examples_and_verbatim_spans(self):
        examples = ROOT / "examples"
        cases = json.loads((examples / "cases.json").read_text(encoding="utf-8"))
        for case in cases:
            with self.subTest(case=case["id"]):
                reference = (examples / case["reference"]).read_text(encoding="utf-8")
                answer = case["answer"]
                expected = case["expected"].copy()
                for claim_number, known_miss in case.get("known_misses", {}).items():
                    expected[int(claim_number) - 1] = known_miss

                report = check_answer(reference, answer)
                self.assertEqual([row["verdict"] for row in report["claims"]], expected)
                self.assertEqual(sum(report["summary"].values()), len(expected))
                for result in report["claims"]:
                    self.assert_span(answer, result["claim"])
                    for evidence in result["evidence"]:
                        self.assert_span(reference, evidence)

    def test_rules_keep_conditions_and_timing_dimensions_separate(self):
        pairs = [
            ("Return fees are not refundable.", "Return fees are refundable.", "contradicted"),
            ("You cannot request a refund.", "You can request a refund.", "contradicted"),
            ("Some fees are refundable.", "Some fees are not refundable.", "unsupported"),
            ("If the seal is intact, you may request a refund.",
             "You may request a refund.", "partially_supported"),
            ("You may request a refund\nif the seal is intact.",
             "You may request a refund.", "partially_supported"),
            ("You may request a refund.\nHowever, opened items are excluded.",
             "You may request a refund.", "unsupported"),
            ("Return fees are refundable.\nReturn fees are not refundable.",
             "Return fees are refundable.", "unsupported"),
            ("Returns are eligible for a refund within 30 days of purchase.",
             "Returns are eligible for a refund within 30 days of approval.", "unsupported"),
            ("Card refunds arrive in 5–10 business days.",
             "Card refunds arrive in 30 business days.", "contradicted"),
            ("Card refunds arrive in 5–10 business days.",
             "Card refunds arrive in 5–10 days.", "unsupported"),
            ("Returns are eligible for a refund within 30 days of purchase if unused.",
             "Returns are eligible for a refund within 60 days of purchase if sealed.",
             "unsupported"),
            ("A refund is available.", "Thank you for contacting us.", "not_checkable"),
            ("A refund is available.", "I am sorry, but a refund is guaranteed.", "unsupported"),
        ]
        for policy, claim, expected in pairs:
            with self.subTest(policy=policy, claim=claim):
                result, = check_answer(policy, claim)["claims"]
                self.assertEqual(result["verdict"], expected)

    def test_cli_json_and_input_errors(self):
        demo = self.run_cli("--demo", "--json")
        self.assertEqual(demo.returncode, 0, demo.stderr)
        self.assertEqual(len(json.loads(demo.stdout)), 5)

        reference = ROOT / "examples" / "shop.txt"
        check = self.run_cli("--reference", reference, "--answer", reference, "--json")
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertEqual(json.loads(check.stdout)["summary"]["supported"], 2)

        missing = self.run_cli("--reference", "missing.txt", "--answer", reference)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("missing.txt", missing.stderr)

        with tempfile.TemporaryDirectory() as directory:
            answer_file = Path(directory) / "answer.txt"
            answer_file.write_bytes(b" \r\n")
            blank = self.run_cli("--reference", reference, "--answer", answer_file)
            self.assertEqual(blank.returncode, 2)
            self.assertIn("must both contain text", blank.stderr)
        with self.assertRaisesRegex(ValueError, "both contain text"):
            check_answer("Refunds are available.", " \n")

    def assert_span(self, source, span):
        self.assertEqual(source[span["start"]:span["end"]], span["text"])
        self.assertEqual(source.count("\n", 0, span["start"]) + 1, span["start_line"])
        self.assertEqual(source.count("\n", 0, span["end"]) + 1, span["end_line"])

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "policy_checker", *args],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
