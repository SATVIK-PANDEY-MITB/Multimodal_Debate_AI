"""Build the static demo site into site/ from the real interface and the recordings."""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SITE = ROOT / "site"
REPOSITORY = "https://github.com/SATVIK-PANDEY-MITB/Multimodal_Debate_AI"

STYLE = """
.demo-banner { background: var(--logical-soft); border-radius: 8px; padding: 12px 16px; margin-bottom: 24px; }
.demo-banner a { color: var(--logical); font-weight: 600; }
.demo-footer { margin-top: 56px; padding-top: 16px; border-top: 1px solid var(--line); color: var(--muted); }
.demo-footer a { color: var(--logical); }
.demo-locked { cursor: default; }
"""


def main():
    shutil.rmtree(SITE, ignore_errors=True)
    SITE.mkdir()

    page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    page = page.replace('<script src="/static/app.js">', '<script src="demo.js"></script>\n  <script src="app.js">')
    page = page.replace("/static/", "").replace("<title>Multimodal Debate AI", "<title>Multimodal Debate AI demo")
    page = page.replace("<p>To ask about your own file, attach a PDF, Word or text document. It stays on this computer.</p>", "")
    page = page.replace(
        "<p>Everything runs on your machine, so a full debate can take a few minutes.</p>",
        "<p>Pick a recorded question, or attach the sample PDF to see a debate about a document.</p>",
    )
    (SITE / "index.html").write_text(page, encoding="utf-8")
    shutil.copy(ROOT / "static" / "app.js", SITE)
    shutil.copy(HERE / "demo.js", SITE)
    (SITE / "style.css").write_text((ROOT / "static" / "style.css").read_text(encoding="utf-8") + STYLE, encoding="utf-8")
    for name in ("dog.png", "chart.png"):
        shutil.copy(ROOT / name, SITE)

    recordings = HERE / "recordings"
    names = ("binary-search", "temperature", "library-fine")
    data = {
        "repository": REPOSITORY,
        "debates": [json.loads((recordings / f"debate-{name}.json").read_text(encoding="utf-8")) for name in names],
        "images": json.loads((recordings / "images.json").read_text(encoding="utf-8")),
    }
    (SITE / "recordings.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    (SITE / ".nojekyll").touch()
    print(f"Built {SITE}")


if __name__ == "__main__":
    main()
