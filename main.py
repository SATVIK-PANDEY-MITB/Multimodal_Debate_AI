"""Command line entry point: debates by default, image analysis with "cv"."""
import argparse
import sys
from pathlib import Path

from config import DEBATE_ROUNDS, LOG_DIR, MAX_ROUNDS, MIN_ROUNDS, OLLAMA_MODEL, OLLAMA_VISION_MODEL
from cv_tools import VALID_CV_MODES, run_cv_mode
from debate import SIDES, iter_debate
from documents import DOCUMENT_TYPES, read_document
from scoring import CRITERIA
from utils import LLMError


def _run_cv_cli(argv):
    parser = argparse.ArgumentParser(prog="main.py cv", description="Analyze an image with a vision model")
    parser.add_argument("--image", required=True, help="Path to the image file")
    parser.add_argument("--mode", choices=VALID_CV_MODES, default="describe", help="What to do with the image")
    parser.add_argument("--question", default="", help="Question for the qa and chart modes")
    parser.add_argument("--model", default="", help=f"Vision model (default: {OLLAMA_VISION_MODEL})")
    args = parser.parse_args(argv)
    print(run_cv_mode(args.image, mode=args.mode, question=args.question or None, model=args.model or None))


def _print_verdict(verdict):
    if verdict:
        print(f"\nJudge: {verdict['winner']} - {verdict['reason']}")
    else:
        print("\nJudge: no usable verdict")


def _print_round(event):
    print(f"\n=== ROUND {event['round']} ===")
    for side in SIDES:
        critique = event["critiques"][side]
        print(f"\n[{side}] critique:")
        if critique is None:
            print("  No usable critique; answer carried forward unchanged.")
        else:
            for name, comment in critique.items():
                if name != "action_items":
                    print(f"  {name}: {comment}")
            for item in critique["action_items"]:
                print(f"  -> {item}")
        print(f"\n[{side}] answer:\n{event['answers'][side]}")

    if event["scores"]:
        print("\nScores (1-10):")
        for side in SIDES:
            values = event["scores"][side]
            parts = ", ".join(f"{name} {values[name]}" for name in CRITERIA)
            print(f"  {side}: {parts} (total {values['total']}/30)")
    else:
        print("\nScores: the model returned no usable scores")
    _print_verdict(event["verdict"])


def run_system(question, rounds=DEBATE_ROUNDS, model=None, log_dir=LOG_DIR, document=None):
    """Run a debate, print it as it happens and return the full record."""
    for event in iter_debate(question, rounds=rounds, model=model, log_dir=log_dir, document=document):
        kind = event["type"]
        if kind == "status":
            print(f"... {event['message']}", file=sys.stderr, flush=True)
        elif kind == "context":
            names = ", ".join(dict.fromkeys(source["source"] for source in event["sources"]))
            print(f"Retrieved context: {names or 'none (no relevant document)'}")
        elif kind == "initial":
            print("\n=== OPENING ANSWERS ===")
            for side in SIDES:
                print(f"\n[{side}]\n{event['answers'][side]}")
        elif kind == "opening_verdict":
            _print_verdict(event["verdict"])
        elif kind == "round":
            _print_round(event)
        elif kind == "done":
            final = event["result"]["final"]
            print("\n=== FINAL WINNER ===")
            print(f"{final['winner'] or 'No decision'} (decided by: {final['decided_by']})")
            print(f"Reason: {final['reason']}")
            if final["answer"]:
                print(f"\n{final['answer']}")
            if event["log_error"]:
                print(f"\nWarning: {event['log_error']}", file=sys.stderr)
            else:
                print(f"\nDebate log saved to: {event['log_path']}")
            return event["result"]


def _run_debate_cli(argv):
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Run a multi-agent debate on a question.",
        epilog='For images: python main.py cv --help. For the web interface: python web.py',
    )
    parser.add_argument("question", nargs="*", help="Question to debate (prompted for if omitted)")
    parser.add_argument(
        "--rounds", type=int, choices=range(MIN_ROUNDS, MAX_ROUNDS + 1), default=DEBATE_ROUNDS,
        help=f"Debate rounds (default: {DEBATE_ROUNDS})",
    )
    parser.add_argument("--model", default=None, help=f"Text model (default: {OLLAMA_MODEL})")
    parser.add_argument("--document", type=Path, help=f"Answer from this file ({', '.join(DOCUMENT_TYPES)})")
    parser.add_argument("--log-dir", default=LOG_DIR, help="Folder for the JSON debate log")
    args = parser.parse_args(argv)
    if args.document and not args.document.is_file():
        raise ValueError(f"Document not found: {args.document}")
    document = read_document(args.document.name, args.document.read_bytes()) if args.document else None
    question = " ".join(args.question) or input("Ask a question: ")
    run_system(question, rounds=args.rounds, model=args.model, log_dir=args.log_dir, document=document)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    for stream in (sys.stdout, sys.stderr):
        # Models emit characters that legacy Windows code pages cannot print.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace", line_buffering=True)
    try:
        if argv and argv[0] in {"cv", "--cv"}:
            _run_cv_cli(argv[1:])
        else:
            _run_debate_cli(argv)
    except (LLMError, ValueError, RuntimeError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
