"""Small client for the local Ollama server."""
import base64
import json

import requests

from config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_REQUEST_TIMEOUT,
    OLLAMA_URL,
    OLLAMA_VISION_MODEL,
)


class LLMError(RuntimeError):
    """A model call failed. The message is safe to show to the user."""


def _generate(model, prompt, max_length, temperature, timeout, images=None, schema=None):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "top_p": 0.9, "num_predict": max_length},
    }
    if images:
        payload["images"] = [base64.b64encode(image).decode("ascii") for image in images]
    if schema:
        payload["format"] = schema

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    except requests.Timeout as error:
        raise LLMError(
            f"{model} did not answer within {timeout} seconds. "
            "Raise OLLAMA_REQUEST_TIMEOUT or use a smaller model."
        ) from error
    except requests.RequestException as error:
        raise LLMError(
            f"Cannot reach Ollama at {OLLAMA_BASE_URL}. Start it with: ollama serve"
        ) from error

    try:
        data = response.json()
    except ValueError as error:
        raise LLMError(f"Ollama returned an unreadable response (HTTP {response.status_code}).") from error

    if response.status_code == 404 and "not found" in str(data.get("error", "")):
        raise LLMError(f"Model {model} is not installed. Install it with: ollama pull {model}")
    if not response.ok or data.get("error"):
        raise LLMError(f"Ollama error (HTTP {response.status_code}): {data.get('error', 'unknown error')}")
    return str(data.get("response") or "").strip()


def call_llm(prompt, max_length=220, temperature=0.2, timeout=OLLAMA_REQUEST_TIMEOUT, model=None):
    """Return non-empty text from the text model, or raise LLMError."""
    model = model or OLLAMA_MODEL
    text = _generate(model, prompt, max_length, temperature, timeout)
    if not text:
        raise LLMError(f"{model} returned an empty answer.")
    return text


def call_llm_json(prompt, schema, validate, max_length=300, model=None):
    """Ask for JSON matching `schema` and return validate(parsed).

    `validate` returns the cleaned value or raises KeyError/TypeError/ValueError.
    Unusable output is retried once; after that None is returned, so callers have
    to handle "the model gave no usable reply" instead of receiving invented data.
    """
    for temperature in (0.0, 0.4):
        raw = _generate(
            model or OLLAMA_MODEL, prompt, max_length, temperature, OLLAMA_REQUEST_TIMEOUT, schema=schema
        )
        try:
            return validate(json.loads(raw))
        except (KeyError, TypeError, ValueError):
            continue
    return None


def call_vision_llm(
    prompt, image, model=None, max_length=220, temperature=0.2,
    timeout=OLLAMA_REQUEST_TIMEOUT, schema=None,
):
    """Send image bytes to the vision model. May return "" (small models do)."""
    return _generate(
        model or OLLAMA_VISION_MODEL, prompt, max_length, temperature, timeout,
        images=[image], schema=schema,
    )


def backend_status(timeout=3):
    """Report whether Ollama is reachable and which models are installed."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=timeout)
        response.raise_for_status()
        models = response.json().get("models", [])
    except (requests.RequestException, ValueError):
        return {"online": False, "text_models": [], "vision_models": []}

    # Older Ollama versions do not report capabilities; list those models in both.
    def supports(entry, capability):
        capabilities = entry.get("capabilities")
        return not capabilities or capability in capabilities

    return {
        "online": True,
        "text_models": [m["name"] for m in models if supports(m, "completion")],
        "vision_models": [m["name"] for m in models if supports(m, "vision")],
    }


def is_installed(model, installed):
    """Ollama treats "llama3" and "llama3:latest" as the same model."""
    return (model if ":" in model else f"{model}:latest") in installed
