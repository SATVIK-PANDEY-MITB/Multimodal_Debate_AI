"""Image modes backed by an Ollama vision model.

Small vision models such as moondream often return an empty string for long,
instruction-heavy prompts. Prompts are therefore short, and where a mode needs a
specific kind of reply it is requested through a JSON schema.
"""
import io
import json
import re

from PIL import Image, ImageOps

from utils import LLMError, call_vision_llm

VALID_CV_MODES = ("describe", "ocr", "qa", "classify", "chart")
IMAGE_LABELS = ("photo", "screenshot", "document", "chart", "diagram", "collage", "other")
NO_TEXT_FOUND = "NO_TEXT_FOUND"
MAX_IMAGE_SIDE = 1600

# moondream sometimes keeps going and invents a follow-up "2. ...? Answer: ..." turn.
_RUNAWAY_TURN = re.compile(r"\n\s*\d+\.\s[^\n]*\?\s*\n\s*Answer:.*", re.DOTALL)


def load_image(source):
    """Validate an image (path or binary file object) and return clean PNG bytes.

    Transparent areas become white: models otherwise see them as solid black.
    """
    try:
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGBA")
    except FileNotFoundError:
        raise ValueError(f"Image not found: {source}") from None
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise ValueError("This file is not an image that can be read. Try a PNG or JPG.") from None

    canvas = Image.new("RGBA", image.size, "white")
    canvas.alpha_composite(image)
    canvas = canvas.convert("RGB")
    canvas.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue()


def _ask_text(prompt, image, model, max_length):
    text = call_vision_llm(prompt, image, model=model, max_length=max_length, temperature=0.0)
    return _RUNAWAY_TURN.sub("", text).strip()


def _ask_field(prompt, image, model, field, max_length, choices=None):
    """Request a single string field as JSON. Returns None if the reply is unusable."""
    value = {"type": "string", "enum": list(choices)} if choices else {"type": "string"}
    schema = {"type": "object", "properties": {field: value}, "required": [field]}
    raw = call_vision_llm(prompt, image, model=model, max_length=max_length, temperature=0.0, schema=schema)
    try:
        return str(json.loads(raw)[field]).strip()
    except (KeyError, TypeError, ValueError):
        return None


def _require(text):
    if not text:
        raise LLMError("The vision model returned no answer for this image. Try another image or vision model.")
    return text


def describe_image(image, model=None):
    return _require(_ask_text("Describe this image.", image, model, 350))


def extract_text_from_image(image, model=None):
    text = _ask_field("What text is written in this image?", image, model, "text", 800)
    if text is None:
        raise LLMError("The vision model gave no usable OCR result for this image.")
    return text or NO_TEXT_FOUND


def answer_image_question(image, question, model=None):
    answer = _ask_text(question, image, model, 220)
    return _require(answer or _ask_field(question, image, model, "answer", 220))


def classify_image(image, model=None):
    label = _ask_field("What type of image is this?", image, model, "label", 40, choices=IMAGE_LABELS)
    if label not in IMAGE_LABELS:
        raise LLMError("The vision model did not return a valid category for this image.")
    return label


def understand_chart(image, question=None, model=None):
    summary = _require(_ask_text("What does this chart show?", image, model, 400))
    if not question:
        return summary
    return f"Answer: {answer_image_question(image, question, model)}\n\nChart summary: {summary}"


def run_cv_mode(source, mode="describe", question=None, model=None):
    """Run one image mode. Raises ValueError for bad input, LLMError for model failures."""
    mode = (mode or "describe").lower().strip()
    if mode not in VALID_CV_MODES:
        raise ValueError(f"Unsupported image mode: {mode}. Choose from: {', '.join(VALID_CV_MODES)}")
    question = (question or "").strip()
    image = load_image(source)

    if mode == "ocr":
        return extract_text_from_image(image, model)
    if mode == "qa":
        return answer_image_question(image, question or "What is in this image?", model)
    if mode == "classify":
        return classify_image(image, model)
    if mode == "chart":
        return understand_chart(image, question, model)
    return describe_image(image, model)
