"""Record real model runs for the demo site. Needs Ollama; takes several minutes.

Usage: python demo/record.py path/to/library-guide.pdf
"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from config import OLLAMA_VISION_MODEL  # noqa: E402
from cv_tools import VALID_CV_MODES, run_cv_mode  # noqa: E402
from debate import iter_debate  # noqa: E402
from documents import read_document  # noqa: E402

DEBATES = [
    ("binary-search", "Why does binary search need sorted data?", 2, False),
    ("temperature", "How does temperature change an LLM's output?", 2, False),
    ("library-fine", "I returned a book 10 days late. How much is the fine, and can I still borrow books?", 1, True),
]
IMAGE_QUESTIONS = {
    ("dog.png", "qa"): "What color is the dog?",
    ("chart.png", "qa"): "What is the title of this chart?",
    ("chart.png", "chart"): "In which month were sales highest?",
}


def save(name, data):
    (HERE / "recordings" / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("recorded", name, flush=True)


images = []
for image in ("dog.png", "chart.png"):
    for mode in VALID_CV_MODES:
        if (image, mode) == ("dog.png", "chart"):
            continue
        question = IMAGE_QUESTIONS.get((image, mode), "")
        entry = {"image": image, "mode": mode, "question": question, "model": OLLAMA_VISION_MODEL}
        try:
            entry["result"] = run_cv_mode(HERE.parent / image, mode, question)
        except RuntimeError as error:
            entry["error"] = str(error)
        images.append(entry)
save("images.json", images)

guide = Path(sys.argv[1])
document = read_document(guide.name, guide.read_bytes())
with tempfile.TemporaryDirectory() as log_dir:
    for name, question, rounds, use_document in DEBATES:
        *_, done = iter_debate(question, rounds, log_dir=log_dir, document=document if use_document else None)
        save(f"debate-{name}.json", done["result"])
