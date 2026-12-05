"""Run the checker on files or show the bundled examples."""

import argparse
import json
import os
import sys
from pathlib import Path

from . import check_answer
from .models import cache_dir, install_models
from .online import jev, openrouter


def _read(path: Path) -> str:
    with path.open(encoding="utf-8", newline="") as source:
        return source.read()


def _demo(model_dir: Path) -> list[dict]:
    directory = Path(__file__).resolve().parents[1] / "examples"
    examples = json.loads(_read(directory / "cases.json"))
    return [
        {
            "case": example["id"],
            "expected": example["expected"],
            **check_answer(_read(directory / example["reference"]), example["answer"],
                           required_facts=example.get("required_facts"), model_dir=model_dir),
        }
        for example in examples
    ]


def _print_report(report: dict) -> None:
    verdicts = report["claims"]
    expected = report.get("expected")
    for index, result in enumerate(verdicts, start=1):
        label = result["verdict"].replace("_", " ").upper()
        print(f'{index}. {label} | {result["claim"]["text"]}')
        print(f'   {result["reason"]}')
        if expected and expected[index - 1] != result["verdict"]:
            expected_label = expected[index - 1].replace("_", " ").upper()
            print(f"   Expected by the example author: {expected_label}")
        for passage in result["evidence"]:
            first, last = passage["start_line"], passage["end_line"]
            location = f"line {first}" if first == last else f"lines {first}-{last}"
            quote = passage["text"].replace("\n", "\n   ")
            section = f' [{passage["section"]}]' if passage["section"] else ""
            print(f"   Policy {location}{section} | {quote}")
    totals = ", ".join(
        f'{count} {verdict.replace("_", " ")}'
        for verdict, count in report["summary"].items()
        if count
    )
    print(f"   Summary: {totals}")
    print(f'   Answer gate: {report["answer_gate"]}')
    for fact in report["coverage"]["facts"]:
        print(f'   Required fact ({fact["verdict"]}): {fact["fact"]}')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="run the bundled examples")
    parser.add_argument("--setup", action="store_true", help="download the pinned CPU models")
    parser.add_argument("--model-dir", type=Path, default=cache_dir(), help="local model directory")
    parser.add_argument("--reference", type=Path, help="UTF-8 policy file")
    parser.add_argument("--answer", type=Path, help="UTF-8 answer file")
    parser.add_argument("--question", help="optional customer question")
    parser.add_argument("--required-facts", type=Path, help="JSON array of required policy facts")
    review = parser.add_mutually_exclusive_group()
    review.add_argument("--openrouter-model", help="opt in to hosted chat-model review")
    review.add_argument("--jev", action="store_true", help="opt in to TypeSafe Jev decisions for unresolved claims")
    parser.add_argument("--json", action="store_true", help="print structured JSON")
    args = parser.parse_args(argv)

    if (args.demo or args.setup) and any(
        (args.reference, args.answer, args.question, args.required_facts, args.openrouter_model, args.jev)
    ):
        parser.error("--demo and --setup do not accept claim input options.")
    if args.demo and args.setup:
        parser.error("Run --setup and --demo as separate commands.")
    if not (args.demo or args.setup or (args.reference and args.answer)):
        parser.error("Supply --setup, --demo, or both --reference and --answer.")

    try:
        if args.setup:
            install_models(args.model_dir)
            print(f"Local CPU models are ready in {args.model_dir}")
            return 0
        if args.demo:
            reports = _demo(args.model_dir)
        else:
            escalation = None
            if args.openrouter_model or args.jev:
                token = os.environ.get("OPENROUTER_API_KEY")
                if not token:
                    parser.error("Hosted review requires OPENROUTER_API_KEY.")
                escalation = jev(token) if args.jev else openrouter(args.openrouter_model, token)
            facts = json.loads(_read(args.required_facts)) if args.required_facts else None
            reports = check_answer(
                _read(args.reference), _read(args.answer), question=args.question,
                required_facts=facts, model_dir=args.model_dir, escalation=escalation,
            )
    except (OSError, ValueError, ImportError) as error:
        print(f"Error: {error}", file=sys.stderr)
        if isinstance(error, ImportError):
            print("Install dependencies with python -m pip install -r requirements.txt.", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(reports, indent=2))
    elif args.demo:
        for report in reports:
            print(f'\n=== {report["case"]} ===')
            _print_report(report)
    else:
        _print_report(reports)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
