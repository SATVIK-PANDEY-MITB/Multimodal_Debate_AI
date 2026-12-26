"""Debate orchestration, independent of any user interface.

iter_debate() yields an event after every meaningful step, so the CLI and the web
app can show progress from the same code. The last event is always "done"; failures
are raised as LLMError after the partial debate has been logged.
"""
import json
import re
from datetime import datetime
from pathlib import Path

from agents import answer_agent, critic_agent, judge_agent, refiner_agent
from config import DEBATE_ROUNDS, LOG_DIR, MAX_ROUNDS, MIN_ROUNDS, OLLAMA_JUDGE_MODEL, OLLAMA_MODEL
from rag import retrieve, retrieve_from_document
from scoring import score_answers, score_leader
from utils import LLMError, call_llm

SIDES = ("logical", "creative")
MAX_QUESTION_CHARS = 2000
MAX_ANSWER_CHARS = 1000
MAX_ANSWER_SENTENCES = 6
DOCUMENT_RULE = (
    "The user attached a document and wants answers from it. These are excerpts from it. "
    "Base the answer on them. If they do not contain the answer, say so instead of guessing."
)

# A sentence ends at . ! or ? before whitespace, but "1. First item" does not end one.
_SENTENCE_END = re.compile(r"(?<=[^\d\s][.!?])\s+")
_META_PREFIX = re.compile(
    r"^\s*(?:"
    r"(?:sure[,!.]?\s*)?here(?:'s| is) (?:the |an |a |my )?(?:rewritten|improved|refined|cleaned|final)[^\n:]*:"
    r"|(?:rewritten|improved|refined|cleaned|final) answer\s*[:\-]"
    r"|answer\s*[:\-]"
    r")\s*",
    re.IGNORECASE,
)
# "Note: I condensed..." and "I've rewritten the answer..." are about the edit; a factual
# "Note: ..." is kept.
_EDIT_NOTE = re.compile(
    r"\n\s*[(*]*(?:Note:?\**:?\s+I(?:'ve)?\s"
    r"|I(?:'ve| have)?\s+(?:rewrote|rewritten|revised|condensed|refined|improved|added|kept)\s).*\Z",
    re.IGNORECASE | re.DOTALL,
)
_LEADING_HEADING = re.compile(r"^\s*#{1,6}\s[^\n]*\n+")


def _strip_meta(text):
    """Remove a leading "Here is the improved answer:" and a trailing note about the edit."""
    text = _META_PREFIX.sub("", text.strip())
    text = _LEADING_HEADING.sub("", text)
    return _EDIT_NOTE.sub("", text).strip()


def _is_too_long(text):
    return len(text) > MAX_ANSWER_CHARS or len(_SENTENCE_END.split(text)) > MAX_ANSWER_SENTENCES


def _shorten(text):
    """Cut at a sentence boundary, keeping line breaks inside the kept part."""
    ends = [match.start() for match in _SENTENCE_END.finditer(text)]
    if len(ends) >= MAX_ANSWER_SENTENCES:
        text = text[: ends[MAX_ANSWER_SENTENCES - 1]]
    if len(text) > MAX_ANSWER_CHARS:
        fitting = [end for end in ends if end <= MAX_ANSWER_CHARS]
        text = text[: fitting[-1]] if fitting else text[:MAX_ANSWER_CHARS].rsplit(" ", 1)[0] + "…"
    return text.strip()


def normalize_answer(text, question, model=None):
    """Keep both answers short and comparable; code blocks are left intact."""
    cleaned = _strip_meta(text) or text.strip()
    if "```" in cleaned or not _is_too_long(cleaned):
        return cleaned

    prompt = f"""Rewrite the answer so it is complete and concise.

Rules:
- Keep the core meaning and factual content.
- Remove notes and self-references.
- No markdown headings.
- Maximum {MAX_ANSWER_SENTENCES} sentences and {MAX_ANSWER_CHARS} characters.

Question:
{question}

Answer:
{cleaned}

Return ONLY the rewritten answer.
"""
    return _shorten(_strip_meta(call_llm(prompt, max_length=280, temperature=0.0, model=model)))


def write_debate_log(payload, log_dir=LOG_DIR):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", payload["question"].lower())[:40].strip("_") or "debate"
    stem = f"debate_{datetime.now():%Y%m%d_%H%M%S}_{slug}"
    path, copy = log_dir / f"{stem}.json", 2
    while path.exists():
        path, copy = log_dir / f"{stem}_{copy}.json", copy + 1
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def list_debates(log_dir=LOG_DIR, limit=20):
    """Completed debates, newest first. Files in other formats are skipped."""
    debates = []
    for path in sorted(Path(log_dir).glob("debate_*.json"), reverse=True):
        record = load_debate(path.name, log_dir)
        if record:
            debates.append({
                "id": path.name,
                "question": record["question"],
                "timestamp": record["timestamp"],
                "winner": record["final"]["winner"],
                "rounds": len(record["rounds"]),
            })
        if len(debates) == limit:
            break
    return debates


def load_debate(name, log_dir=LOG_DIR):
    """Return a completed debate by file name, or None. Only plain log names are accepted."""
    if not re.fullmatch(r"debate_[a-z0-9_]+\.json", name):
        return None
    try:
        record = json.loads((Path(log_dir) / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(record, dict) and record.get("status") == "completed" and record.get("final"):
        return record
    return None


def _save_log(record, log_dir):
    """Return (path, error). A full disk or bad path must not cost a finished debate."""
    try:
        return str(write_debate_log(record, log_dir)), None
    except OSError as error:
        return None, f"The debate log could not be saved: {error.strerror or error}"


def validate_request(question, rounds):
    """Return a cleaned question, or raise ValueError with a readable message."""
    question = question.strip() if isinstance(question, str) else ""
    if not question:
        raise ValueError("Question cannot be empty.")
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"Question is too long (maximum {MAX_QUESTION_CHARS} characters).")
    if isinstance(rounds, bool) or not isinstance(rounds, int) or not MIN_ROUNDS <= rounds <= MAX_ROUNDS:
        raise ValueError(f"Rounds must be a whole number from {MIN_ROUNDS} to {MAX_ROUNDS}.")
    return question


def _final_decision(verdict, scores):
    """The judge decides. Scores break in only when the judge gave no usable verdict."""
    if verdict:
        return {"winner": verdict["winner"], "reason": verdict["reason"], "decided_by": "judge"}
    leader = score_leader(scores)
    if leader:
        return {
            "winner": leader,
            "reason": "The judge gave no usable verdict, so the higher score total decided.",
            "decided_by": "scores",
        }
    return {
        "winner": None,
        "reason": "The judge gave no usable verdict and the scores do not separate the answers.",
        "decided_by": "none",
    }


def iter_debate(question, rounds=DEBATE_ROUNDS, model=None, log_dir=LOG_DIR, document=None):
    """Run a debate and yield progress events (dicts with a "type" key).

    `document` is the result of documents.read_document(). When given, it replaces the
    local knowledge base as the source of context.
    """
    question = validate_request(question, rounds)
    model = model or OLLAMA_MODEL
    judge_model = OLLAMA_JUDGE_MODEL or model

    sources = retrieve_from_document(question, document) if document else retrieve(question)
    context = "\n\n".join(source["text"] for source in sources)
    if document:
        context = f"{DOCUMENT_RULE}\n\n{context}"
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "status": "failed",
        "question": question,
        "model": model,
        "judge_model": judge_model,
        "rounds_requested": rounds,
        "document": document["name"] if document else None,
        "sources": sources,
        "initial_answers": {},
        "opening_verdict": None,
        "rounds": [],
        "final": None,
    }
    yield {"type": "context", "sources": sources, "document": record["document"]}

    try:
        answers = {}
        for side in SIDES:
            yield {"type": "status", "message": f"{side.title()} agent is writing an opening answer"}
            answers[side] = normalize_answer(
                answer_agent(context, question, style=side, model=model), question, model
            )
            record["initial_answers"][side] = answers[side]
        yield {"type": "initial", "answers": dict(answers)}

        yield {"type": "status", "message": "Judge is comparing the opening answers"}
        verdict = judge_agent(answers["logical"], answers["creative"], context, question, model=judge_model)
        record["opening_verdict"] = verdict
        yield {"type": "opening_verdict", "verdict": verdict}

        scores = None
        for number in range(1, rounds + 1):
            critiques = {}
            for side in SIDES:
                yield {"type": "status", "message": f"Round {number}: critic is reviewing the {side} answer"}
                critiques[side] = critic_agent(context, question, answers[side], model=model)

            for side in SIDES:
                # Without a real critique there is nothing to act on: keep the answer.
                if critiques[side] is None:
                    continue
                yield {"type": "status", "message": f"Round {number}: refining the {side} answer"}
                answers[side] = normalize_answer(
                    refiner_agent(context, question, answers[side], critiques[side], model=model),
                    question,
                    model,
                )

            yield {"type": "status", "message": f"Round {number}: scoring and judging"}
            # Alternate which answer is shown first, starting opposite to the opening verdict.
            pair = (answers["logical"], answers["creative"], context, question)
            swap = number % 2 == 1
            scores = score_answers(*pair, model=judge_model, swap=swap)
            previous = verdict
            verdict = judge_agent(*pair, model=judge_model, swap=swap)
            entry = {
                "round": number,
                "critiques": critiques,
                "answers": dict(answers),
                "scores": scores,
                "score_leader": score_leader(scores),
                "verdict": verdict,
                "winner_changed": bool(verdict and previous and verdict["winner"] != previous["winner"]),
            }
            record["rounds"].append(entry)
            yield {"type": "round", **entry}
    except LLMError:
        # Minutes of local inference may already be in here; keep what finished.
        if record["initial_answers"]:
            _save_log(record, log_dir)
        raise

    final = _final_decision(verdict, scores)
    final["answer"] = answers[final["winner"]] if final["winner"] else None
    record.update(status="completed", final=final)
    log_path, log_error = _save_log(record, log_dir)
    yield {"type": "done", "result": record, "log_path": log_path, "log_error": log_error}
