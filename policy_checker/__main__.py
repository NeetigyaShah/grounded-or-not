"""Run the checker on files or show the bundled examples."""

import argparse
import json
import sys
from pathlib import Path

from . import check_answer


def _read(path: Path) -> str:
    with path.open(encoding="utf-8", newline="") as source:
        return source.read()


def _demo() -> list[dict]:
    directory = Path(__file__).resolve().parents[1] / "examples"
    examples = json.loads(_read(directory / "cases.json"))
    return [
        {
            "case": example["id"],
            "expected": example["expected"],
            **check_answer(_read(directory / example["reference"]), example["answer"]),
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
            print(f"   Policy {location} | {quote}")
    totals = ", ".join(
        f'{count} {verdict.replace("_", " ")}'
        for verdict, count in report["summary"].items()
        if count
    )
    print(f"   Summary: {totals}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="run the bundled examples")
    parser.add_argument("--reference", type=Path, help="UTF-8 policy file")
    parser.add_argument("--answer", type=Path, help="UTF-8 answer file")
    parser.add_argument("--json", action="store_true", help="print structured JSON")
    args = parser.parse_args(argv)

    if args.demo and (args.reference or args.answer):
        parser.error("--demo cannot be combined with --reference or --answer.")
    if not args.demo and not (args.reference and args.answer):
        parser.error("Supply --demo or both --reference and --answer.")

    try:
        reports = _demo() if args.demo else check_answer(_read(args.reference), _read(args.answer))
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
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
