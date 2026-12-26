"""Numeric scoring of the two answers. Scores are advisory; the judge decides."""
from utils import call_llm_json

CRITERIA = ("correctness", "clarity", "confidence")

_SIDE = {
    "type": "object",
    "properties": {name: {"type": "integer", "minimum": 1, "maximum": 10} for name in CRITERIA},
    "required": list(CRITERIA),
}
SCORE_SCHEMA = {
    "type": "object",
    "properties": {"answer_1": _SIDE, "answer_2": _SIDE},
    "required": ["answer_1", "answer_2"],
}


def _validate_scores(data):
    def side(values):
        scores = {}
        for name in CRITERIA:
            value = values[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 1 <= value <= 10:
                raise ValueError(f"{name} out of range: {value!r}")
            scores[name] = value
        scores["total"] = sum(scores.values())
        return scores

    return {"logical": side(data["answer_1"]), "creative": side(data["answer_2"])}


def score_answers(logical, creative, context, question, model=None):
    """Return 1-10 scores per side plus totals, or None if the model gave none."""
    prompt = f"""You are a scoring AI. Score both answers from 1 to 10 on:
- correctness
- clarity
- confidence (how well supported the claims are)

Question:
{question}

Context:
{context or "(none)"}

Answer 1:
{logical}

Answer 2:
{creative}

Return JSON only."""
    return call_llm_json(prompt, SCORE_SCHEMA, _validate_scores, max_length=200, model=model)


def score_leader(scores):
    """Side with the higher total, or None for a tie or missing scores."""
    if not scores or scores["logical"]["total"] == scores["creative"]["total"]:
        return None
    return max(("logical", "creative"), key=lambda side: scores[side]["total"])
