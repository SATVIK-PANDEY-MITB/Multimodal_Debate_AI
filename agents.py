"""The four debate roles: answer, critic, refiner and judge."""
import json
import re

from utils import call_llm, call_llm_json

CRITIQUE_FIELDS = ("correctness", "clarity", "relevance", "completeness", "conciseness", "grammar")

CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        **{name: {"type": "string"} for name in CRITIQUE_FIELDS},
        "action_items": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    },
    "required": [*CRITIQUE_FIELDS, "action_items"],
}

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "winner": {"type": "string", "enum": ["ANSWER_1", "ANSWER_2"]},
    },
    "required": ["reason", "winner"],
}


# -------------------------------
# ANSWER AGENT
# -------------------------------
def answer_agent(context, question, style="logical", model=None):

    style_rules = {
        "logical": (
            "Style: precise, structured, technical.\n"
            "Explain step-by-step if needed.\n"
            "Focus on correctness and completeness."
        ),
        "creative": (
            "Style: intuitive and engaging.\n"
            "Use ONE analogy or example if useful.\n"
            "Keep explanation accurate but easy to understand."
        ),
    }

    selected_style = style_rules.get(style, style_rules["logical"])

    prompt = f"""
You are a high-quality AI assistant.

{selected_style}

STRICT RULES:
- Answer ONLY the question.
- Use context ONLY if it is relevant and helpful.
- If context is empty or weak, rely on your own knowledge.
- Use your internal knowledge to provide accurate and complete answers.
- Do NOT say "based on context" explicitly.
- Do NOT repeat sentences.
- Be concise but COMPLETE.
- If question asks multiple parts → answer ALL parts.
- Use clean formatting when needed (bullets/code).
- Ensure no part is cut off.

Question:
{question}

Context:
{context}

Output:
Return ONLY the final answer.
"""

    return call_llm(
        prompt,
        max_length=400,
        temperature=0.6 if style == "creative" else 0.2,
        model=model,
    )


# -------------------------------
# CRITIC AGENT
# -------------------------------
def _validate_critique(data):
    critique = {name: str(data[name]).strip() for name in CRITIQUE_FIELDS}
    critique["action_items"] = [str(item).strip() for item in data["action_items"] if str(item).strip()]
    return critique


def critic_agent(context, question, answer, model=None):
    """Return structured feedback, or None if the model gave no usable critique."""
    prompt = f"""
You are a strict expert reviewer.

Evaluate the answer on correctness, clarity, relevance, completeness, conciseness and grammar.
Write one short, specific sentence for each.
Then list up to 3 action_items that would most improve this answer.
Return JSON only.

Question:
{question}

Context:
{context or "(none)"}

Answer:
{answer}
"""
    return call_llm_json(prompt, CRITIC_SCHEMA, _validate_critique, max_length=400, model=model)


# -------------------------------
# REFINER AGENT
# -------------------------------
def refiner_agent(context, question, answer, feedback, model=None):

    feedback_text = json.dumps(feedback)

    prompt = f"""
You are an expert editor.

Task:
Improve the answer using feedback.

STRICT RULES:
- Do NOT copy original sentences.
- You MUST rewrite the answer, not lightly edit it.
- Fix all weaknesses from feedback.
- MUST improve correctness OR completeness.
- Improve depth OR clarity OR structure.
- Add missing details if needed.
- Keep it concise but COMPLETE.
- Answer ALL parts of the question.
- Ensure answer is NOT cut off.

Question:
{question}

Context:
{context}

Original Answer:
{answer}

Feedback:
{feedback_text}

Output:
Return ONLY improved answer.
"""

    return call_llm(
        prompt,
        max_length=450,
        temperature=0.2,
        model=model,
    )


# -------------------------------
# JUDGE AGENT
# -------------------------------
def _validate_verdict(data, first, second):
    winner = {"ANSWER_1": first, "ANSWER_2": second}[data["winner"]]
    # Readers never see the ANSWER_1/ANSWER_2 labels, so use the agent names instead.
    reason = re.sub(r"\banswer[ _]?1\b", f"the {first} answer", str(data["reason"]), flags=re.IGNORECASE)
    reason = re.sub(r"\banswer[ _]?2\b", f"the {second} answer", reason, flags=re.IGNORECASE).strip()
    reason = re.sub(r"(^|[.!?]\s+)the ", r"\1The ", reason)
    return {"winner": winner, "reason": reason}


def judge_agent(logical, creative, context, question, model=None, swap=False):
    """Return {"winner": "logical"|"creative", "reason": str}, or None if undecided.

    `swap` shows the creative answer first, to even out position bias over a debate.
    """
    first, second = ("creative", "logical") if swap else ("logical", "creative")
    answers = {"logical": logical, "creative": creative}
    prompt = f"""
You are a strict evaluator.

Compare ANSWER_1 and ANSWER_2 based on:
- correctness (MOST IMPORTANT)
- completeness
- clarity

Rules:
- Prefer the more COMPLETE answer if correctness is equal.
- Prefer correctness over style.
- Ignore style differences unless clarity is affected.

Give a short reason, then the winner. Return JSON only.

Question:
{question}

Context:
{context or "(none)"}

ANSWER_1:
{answers[first]}

ANSWER_2:
{answers[second]}
"""
    return call_llm_json(
        prompt, JUDGE_SCHEMA, lambda data: _validate_verdict(data, first, second), max_length=250, model=model
    )
