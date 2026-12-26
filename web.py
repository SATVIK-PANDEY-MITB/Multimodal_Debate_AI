"""Local web interface. Run with: python web.py"""
import json

from flask import Flask, Response, jsonify, request, send_from_directory

from config import (
    BASE_DIR, DEBATE_ROUNDS, MAX_ROUNDS, MIN_ROUNDS, OLLAMA_BASE_URL, OLLAMA_MODEL,
    OLLAMA_VISION_MODEL, WEB_PORT,
)
from cv_tools import VALID_CV_MODES, run_cv_mode
from debate import MAX_QUESTION_CHARS, iter_debate, list_debates, load_debate, validate_request
from documents import DOCUMENT_TYPES, read_document
from utils import LLMError, backend_status, is_installed

SAMPLE_IMAGES = ("dog.png", "chart.png")

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/samples/<name>")
def sample_image(name):
    if name not in SAMPLE_IMAGES:
        return jsonify(error="Unknown sample image."), 404
    return send_from_directory(BASE_DIR, name)


@app.get("/api/status")
def status():
    backend = backend_status()
    return jsonify(
        **backend,
        base_url=OLLAMA_BASE_URL,
        text_model=OLLAMA_MODEL,
        text_model_ready=is_installed(OLLAMA_MODEL, backend["text_models"]),
        vision_model=OLLAMA_VISION_MODEL,
        vision_model_ready=is_installed(OLLAMA_VISION_MODEL, backend["vision_models"]),
        rounds={"default": DEBATE_ROUNDS, "min": MIN_ROUNDS, "max": MAX_ROUNDS},
        document_types=DOCUMENT_TYPES,
        max_question_chars=MAX_QUESTION_CHARS,
    )


@app.get("/api/debates")
def debates():
    return jsonify(list_debates())


@app.get("/api/debates/<name>")
def saved_debate(name):
    record = load_debate(name)
    return jsonify(record) if record else (jsonify(error="This saved debate could not be opened."), 404)


@app.post("/api/debate")
def debate():
    """Stream debate events as newline-delimited JSON.

    Accepts JSON, or a multipart form when a document is attached.
    """
    upload = request.files.get("document")
    data = request.form.to_dict() if request.form else request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object with a question."), 400
    rounds = data.get("rounds", DEBATE_ROUNDS)
    model = data.get("model") or None
    document = None
    try:
        if request.form and str(rounds).isdigit():
            rounds = int(rounds)
        question = validate_request(data.get("question"), rounds)
        if model is not None and not isinstance(model, str):
            raise ValueError("Model must be a name.")
        if upload and upload.filename:
            document = read_document(upload.filename, upload.read())
    except ValueError as error:
        return jsonify(error=str(error)), 400

    def stream():
        # The response has already started, so failures travel as events. If the
        # browser disconnects, the debate stops before its next model call.
        try:
            for event in iter_debate(question, rounds=rounds, model=model, document=document):
                yield json.dumps(event) + "\n"
        except (LLMError, RuntimeError, OSError) as error:
            app.logger.warning("Debate failed: %s", error)
            yield json.dumps({"type": "error", "message": str(error)}) + "\n"

    return Response(stream(), mimetype="application/x-ndjson")


@app.post("/api/image")
def image():
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return jsonify(error="Choose an image first."), 400
    mode = request.form.get("mode", "describe")
    question = request.form.get("question", "").strip()
    if mode not in VALID_CV_MODES:
        return jsonify(error=f"Unsupported image mode: {mode}."), 400
    if mode == "qa" and not question:
        return jsonify(error="Enter a question about the image."), 400
    if len(question) > MAX_QUESTION_CHARS:
        return jsonify(error=f"Question is too long (maximum {MAX_QUESTION_CHARS} characters)."), 400

    model = request.form.get("model") or OLLAMA_VISION_MODEL
    try:
        result = run_cv_mode(upload.stream, mode=mode, question=question, model=model)
    except ValueError as error:
        return jsonify(error=str(error)), 400
    except LLMError as error:
        return jsonify(error=str(error)), 502
    return jsonify(result=result, mode=mode, model=model)


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="The file is larger than 15 MB."), 413


if __name__ == "__main__":
    # Local only: there is no authentication, so do not expose this to a network.
    print(f"Multimodal Debate AI: http://127.0.0.1:{WEB_PORT}")
    app.run(host="127.0.0.1", port=WEB_PORT, threaded=True)
