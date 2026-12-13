"""Command line interface: python -m talent_scout "Data Analyst, Bangalore" """

from __future__ import annotations

import argparse
import json
import logging
import sys

from .runner import Run, check_credentials, save_outputs


def _ask_questions(questions: list[str]) -> list[str]:
    print("\nThe agent needs a bit more information:")
    answers = []
    for i, q in enumerate(questions, 1):
        answers.append(input(f"  {i}. {q}\n     > ").strip())
    return answers


def _review_plan(plan: dict) -> object:
    print("\nProposed search plan:")
    print(json.dumps(plan, indent=2))
    raw = input("Press Enter to approve, or paste a JSON object with fields to change: ").strip()
    return json.loads(raw) if raw else True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="talent_scout", description="Talent Market Scout Agent")
    ap.add_argument("request", help='hiring request, e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--review-plan", action="store_true", help="pause to approve/edit the search plan")
    ap.add_argument("--out", help="directory to write brief.json, brief.md, questions.json, evidence.json")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    problems = check_credentials()
    if problems:
        print("Setup needed:\n- " + "\n- ".join(problems), file=sys.stderr)
        return 2

    run = Run()
    run.start(args.request, review_plan=args.review_plan)
    while run.pending:  # the graph is paused: ask the user, then resume the same thread
        kind = run.pending["type"]
        if kind == "clarify":
            run.resume(_ask_questions(run.pending["questions"]))
        elif kind == "approve_plan":
            try:
                run.resume(_review_plan(run.pending["plan"]))
            except json.JSONDecodeError:
                print("Not valid JSON; keeping the plan as is.")
                run.resume(True)

    print("\n" + run.result["brief_markdown"])
    if args.out:
        print(f"\nSaved to {save_outputs(run.result, args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
