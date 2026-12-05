import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from policy_checker import check_answer
from policy_checker.checker import Finding, _find
from policy_checker.constraints import aligned_conflict, details_missing, stronger_modal
from policy_checker.evidence import Document
from policy_checker.models import cache_dir, load_models
from policy_checker.online import _verified_result, jev


ROOT = Path(__file__).resolve().parents[1]


class CheckerTests(unittest.TestCase):
    def test_exact_detail_guards(self):
        self.assertTrue(aligned_conflict("The bay holds up to 20 drives.", "The bay holds up to six drives."))
        self.assertFalse(aligned_conflict(
            "The bay holds up to 20 drives.", "The server holds up to six drives.",
        ))
        self.assertTrue(aligned_conflict("The offer expires on 2027-02-01.", "The offer expires on 2027-02-10."))
        self.assertTrue(aligned_conflict("This port is active.", "This port is not active."))
        self.assertFalse(aligned_conflict("Some ports are active.", "Some ports are not active."))
        self.assertTrue(stronger_modal("Customers must register.", "Customers may register."))
        self.assertFalse(details_missing("It costs $1,250.", "The total is $1250."))
        self.assertTrue(details_missing("Use kit EF-52.", "Use kit EF-50."))
        self.assertTrue(details_missing('The status is "Service Active".', "The status is Service Pending."))

    def test_verbatim_spans_and_attached_exception(self):
        source = "# Hardware\r\n\r\nThe device works outdoors.\r\nHowever, a cover is required outside."
        first = Document(source).passages()[0]
        self.assertEqual(first.section, "Hardware")
        self.assertEqual(first.span.start_line, 3)
        self.assertEqual(first.span.end_line, 4)
        self.assertIn("However", first.span.text)
        self.assert_span(source, first.citation())

    def test_hosted_response_requires_a_literal_quote(self):
        source = "# Coverage\n\nA battery is covered for defects. It is inspected on arrival."
        passage = Document(source).passages()[0]
        reply = {"verdict": "supported", "passage": 0,
                 "quote": "A battery is covered for defects.", "reason": "The warranty covers defects."}
        found = _verified_result(reply, (passage,))
        self.assert_span(source, found.evidence[0].citation())
        self.assertIsNone(_verified_result({**reply, "quote": "A battery is always covered."}, (passage,)))
        self.assertIsNone(_verified_result({**reply, "passage": -1}, (passage,)))

    def test_jev_uses_typed_choices_and_cites_the_original_passage(self):
        source = "# Hardware\n\nThe cover resists rain.\n\nThe cover does not seal the charging port."
        first, second = Document(source).passages()
        yes = jev_choice("supported", 0.96, 0.01, 0.03)
        no = jev_choice("contradicted", 0.01, 0.96, 0.03)
        unsure = jev_choice("insufficient", 0.20, 0.19, 0.61)
        cases = [
            ({"passage_1": yes, "passage_2": unsure}, "supported"),
            ({"passage_1": unsure, "passage_2": no}, "contradicted"),
            ({"passage_1": yes, "passage_2": no}, None),
            ({"passage_1": yes}, None),
            ({"passage_1": unsure, "passage_2": unsure}, None),
        ]
        for answers, expected in cases:
            with self.subTest(answers=answers), patch(
                "policy_checker.online._post_json", return_value={"answers": answers},
            ) as post:
                result = jev("test-token")("The cover protects the port from showers.", (first, second))
                url, _, body = post.call_args.args
                self.assertEqual(url, "https://openrouter.ai/api/alpha/decisions")
                self.assertEqual(body["model"], "typesafe/jev-1.14")
                self.assertEqual(set(body["state"]), {"claim", "passage_1", "passage_2"})
                self.assertEqual(body["questions"]["passage_1"]["type"], "choice")
                self.assertEqual(result.verdict if result else None, expected)
                if result:
                    self.assertEqual(result.source, "jev")
                    self.assert_span(source, result.evidence[0].citation())

        with patch("policy_checker.online._post_json", side_effect=TimeoutError):
            self.assertIsNone(jev("test-token")("A claim.", (first,)))

    def test_jev_only_reviews_eligible_local_uncertainty(self):
        qualified, plain = Document("Use the hub only if it is grounded.\n\nSecure the hub to a wall.").passages()
        judge = Mock(return_value=None)
        index = Mock()
        with patch("policy_checker.checker._review_candidates") as review:
            review.return_value = Finding("inconclusive", "Local doubt.", (qualified, plain), "local-review")
            result = _find("The hub can be put into service.", index, None, None, judge)
            judge.assert_called_once_with("The hub can be put into service.", (plain,))
            self.assertEqual(result.verdict, "inconclusive")

            judge.reset_mock()
            review.return_value = Finding("contradicted", "The limit is lower.", (plain,), "exact-detail")
            _find("The hub can be put into service.", index, None, None, judge)
            judge.assert_not_called()

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "both contain text"):
            check_answer("A plan is available.", " \n")
        with self.assertRaisesRegex(ValueError, "JSON array"):
            check_answer("A plan is available.", "A plan is available.", required_facts="a fact")
        invalid = subprocess.run(
            [sys.executable, "-m", "policy_checker", "--demo", "--setup"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(invalid.returncode, 2)

    def test_live_models_against_public_and_original_cases(self):
        if not (cache_dir() / "nli" / "model_quint8_avx2.onnx").is_file():
            self.skipTest("Run python -m policy_checker --setup to run the live model tests.")
        models = load_models(cache_dir())
        examples = ROOT / "examples"
        cases = json.loads((examples / "cases.json").read_text(encoding="utf-8"))
        with patch("socket.create_connection", side_effect=AssertionError("Unexpected network call")):
            for case in cases:
                with self.subTest(case=case["id"]):
                    reference = (examples / case["reference"]).read_text(encoding="utf-8")
                    answer = case["answer"]
                    expected = case["expected"].copy()
                    for number, known_miss in case.get("known_misses", {}).items():
                        expected[int(number) - 1] = known_miss
                    report = check_answer(reference, answer, required_facts=case.get("required_facts"), models=models)
                    self.assertEqual([row["verdict"] for row in report["claims"]], expected)
                    self.assertEqual(len(expected), sum(report["summary"].values()))
                    actual_coverage = [row["verdict"] for row in report["coverage"]["facts"]]
                    self.assertEqual(actual_coverage, case.get("expected_coverage", []))
                    for result in report["claims"]:
                        self.assert_span(answer, result["claim"])
                        for evidence in result["evidence"]:
                            self.assert_span(reference, evidence)

            # The only usable evidence appears beyond the lexical terms and top-k prefix.
            noise = "\n\n".join(f"Section {n}:\nThe office opens at noon." for n in range(20))
            result = check_answer(
                noise + "\n\nHardware coverage:\nManufacturing defects in the display are covered.",
                "The screen is covered if it has a factory defect.", models=models,
            )
            row, = result["claims"]
            self.assertEqual(row["verdict"], "supported")
            self.assertEqual(row["evidence"][0]["section"], "Hardware coverage")

    def assert_span(self, source, span):
        self.assertEqual(source[span["start"]:span["end"]], span["text"])
        self.assertEqual(source.count("\n", 0, span["start"]) + 1, span["start_line"])
        self.assertEqual(source.count("\n", 0, span["end"] - 1) + 1, span["end_line"])


def jev_choice(choice, support, contradiction, insufficient):
    return {
        "type": "choice", "choice": choice,
        "probabilities": {"supported": support, "contradicted": contradiction, "insufficient": insufficient},
    }
