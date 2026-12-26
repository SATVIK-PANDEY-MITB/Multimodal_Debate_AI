"""Compare a single answer with the debate's final answer on questions with known answers.

Usage (Ollama must be running): python evaluation/evaluate.py --rounds 1

The baseline is the logical agent's opening answer from the same debate, so both sides
see the same prompt and context. An answer counts as correct if it matches an accepted
pattern. That is a rough check: it can miss odd phrasing or accept a lucky mention, so
the full answers are saved for review.
"""
import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from debate import iter_debate  # noqa: E402
from utils import LLMError  # noqa: E402


def is_correct(answer, patterns):
    text = (answer or "").replace("**", "")
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def main():
    parser = argparse.ArgumentParser(description="Does debating beat a single answer?")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--model", default=None)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()

    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    results, started, model = [], time.time(), None
    with tempfile.TemporaryDirectory() as log_dir:
        for item in questions:
            try:
                *_, done = iter_debate(item["question"], args.rounds, args.model, log_dir)
            except LLMError as error:
                raise SystemExit(f"Stopped: {error}")
            record = done["result"]
            model = record["model"]
            row = {
                "question": item["question"],
                "single_answer": record["initial_answers"]["logical"],
                "debate_answer": record["final"]["answer"],
                "single_correct": is_correct(record["initial_answers"]["logical"], item["accept"]),
                "debate_correct": is_correct(record["final"]["answer"], item["accept"]),
            }
            results.append(row)
            print(f"single {'ok ' if row['single_correct'] else 'BAD'} | "
                  f"debate {'ok ' if row['debate_correct'] else 'BAD'} | {item['question']}", flush=True)

    summary = {
        "model": model,
        "rounds": args.rounds,
        "questions": len(results),
        "single_correct": sum(r["single_correct"] for r in results),
        "debate_correct": sum(r["debate_correct"] for r in results),
        "fixed_by_debate": sum(r["debate_correct"] and not r["single_correct"] for r in results),
        "broken_by_debate": sum(r["single_correct"] and not r["debate_correct"] for r in results),
        "minutes": round((time.time() - started) / 60, 1),
    }
    args.output.write_text(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
