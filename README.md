# Multimodal Debate AI

[![Tests](https://github.com/SATVIK-PANDEY-MITB/Multimodal_Debate_AI/actions/workflows/tests.yml/badge.svg)](https://github.com/SATVIK-PANDEY-MITB/Multimodal_Debate_AI/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Two AI agents answer the same question, a critic reviews them, they revise, and a judge picks the stronger answer. It also describes, reads and questions images. Everything runs locally through [Ollama](https://ollama.com): no paid API and no data leaving your machine.

**[Try the demo](https://satvik-pandey-mitb.github.io/Multimodal_Debate_AI/)**: recorded runs in the real interface, nothing to install. To ask your own questions and attach your own files, [run it locally](#setup).

![Debate result showing the winning answer, the judge's reason and the scores per round](docs/screenshots/debate-result.png)

## Why this project exists

A single prompt gives you a single answer and no sense of its weak points. This project makes the model argue with itself in the open: you see two competing answers, the specific criticism each one received, how it changed, and why one was preferred. It is a compact way to study multi-agent reasoning, critique loops and LLM-as-judge selection on ordinary hardware.

## Features

- **Multi-agent debate** with Answer (logical and creative), Critic, Refiner and Judge roles, for 1 to 5 rounds
- **Web interface** that streams each round as it finishes, plus a **command line interface** on the same backend
- **Fairer judging**: the order of the two answers alternates between verdicts, and a separate judge model can be set
- **Past debates** can be reopened in the browser without running the model again
- **Ask about your own document**: attach a PDF, Word, text or Markdown file and the debate answers from it
- **Local document retrieval** that adds context from `docs/` only when a document is relevant
- **Five image modes**: describe, OCR, question answering, classification and chart analysis
- **Structured model output**: judge, critic and score replies are requested through JSON schemas and validated
- **Visible failures**: if Ollama is offline, a model is missing or a reply is unusable, the app says so and never fills in a made-up result
- **JSON logs** of every debate ([sample from a real run](examples/sample_debate.json))

## Screenshots

All screenshots show real runs with `llama3` and `moondream`.

| | |
|---|---|
| ![Debate start screen with question box, model and round selectors](docs/screenshots/debate-start.png) | ![Round view with both answers, scores and critiques](docs/screenshots/debate-round.png) |
| **Start a debate** or reopen a past one | **Inside a round**: revised answers, scores and the critique behind each revision |
| ![Image tab with a generated description of a puppy](docs/screenshots/image-description.png) | ![OCR result for the sample chart](docs/screenshots/image-ocr.png) |
| **Image description** of the bundled `dog.png` | **OCR** on the bundled `chart.png`: the title is read, the axis labels are missed |
| ![Debate answered from an attached PDF](docs/screenshots/document-debate.png) | ![Debate in progress](docs/screenshots/debate-running.png) |
| **Ask about a document**: the answer comes from an attached PDF (a made-up library guide) | **Live progress** while the agents work |
| ![Notice explaining that Ollama is not reachable](docs/screenshots/ollama-offline.png) | <img src="docs/screenshots/debate-mobile.png" alt="Debate result on a phone-sized screen" width="260"> |
| **Ollama offline** (pointed at an unused port): what is wrong and how to fix it | **Mobile layout** |

## How a debate works

```mermaid
flowchart TD
    Q[Question] --> R[Retrieve relevant documents]
    R --> L[Logical answer]
    R --> C[Creative answer]
    L --> J0[Judge: opening verdict]
    C --> J0
    J0 --> K[Critic reviews both answers]
    K --> F[Refiner revises both answers]
    F --> S[Score both answers]
    S --> J[Judge: round verdict]
    J -->|more rounds| K
    J -->|last round| W[Final winner and JSON log]
```

- The verdict after the last round is the final decision. Scores (correctness, clarity and confidence, 1 to 10 each) are shown for comparison and **do not** override the judge.
- Scores decide only when the judge gives no usable verdict. If they are tied or missing too, the result is "No decision".
- If the critic gives no usable review of an answer, that answer is carried forward unchanged.
- If a model call fails midway, the debate stops with an error and the finished part is still logged.

## Architecture

```mermaid
flowchart LR
    CLI[main.py] --> D[debate.py]
    WEB[web.py + static/] --> D
    CLI --> V[cv_tools.py]
    WEB --> V
    D --> RAG[rag.py]
    CLI --> DOC[documents.py]
    WEB --> DOC
    D --> A[agents.py]
    D --> SC[scoring.py]
    A --> U[utils.py]
    SC --> U
    V --> U
    U --> O[(Ollama)]
    D --> LOG[(logs/*.json)]
```

`debate.py` yields an event after each step. The CLI prints those events and the web server streams them to the browser as newline-delimited JSON, so both show exactly the same debate.

**Tech stack:** Python, Flask, Requests, Pillow, pypdf, python-dotenv, Ollama, and plain HTML/CSS/JavaScript with no build step.

```text
Multimodal_Debate_AI/
├── main.py                      Command line interface
├── web.py                       Web server and JSON API
├── static/                      Web interface (HTML, CSS, JavaScript)
├── debate.py                    Debate orchestration and logging
├── agents.py                    Answer, Critic, Refiner and Judge prompts
├── scoring.py                   Score both answers
├── documents.py                 Read attached PDF, Word and text files
├── rag.py                       Document retrieval
├── cv_tools.py                  Image modes
├── utils.py                     Ollama client and error handling
├── config.py                    Settings from the environment or .env
├── docs/                        Knowledge base (*.txt) and screenshots/
├── examples/sample_debate.json  Log of a real debate
├── demo/                        Source of the online demo and its recordings
├── evaluation/                  Debate vs. single answer: script, questions, results
├── .github/workflows/tests.yml  Runs the tests on every push
├── tests/                       Automated tests (no model needed)
├── dog.png, chart.png           Sample images
├── create_chart.py              Regenerates chart.png (needs matplotlib and numpy)
├── requirements.txt             Required packages
├── requirements-embeddings.txt  Optional semantic retrieval
├── LICENSE                      MIT License
└── .env.example                 Settings template
```

## Setup

You need **Python 3.10+** and **[Ollama](https://ollama.com/download) 0.5 or newer** (for JSON schema output).

**1. Download the models** (about 4.7 GB and 1.7 GB):

```bash
ollama pull llama3
ollama pull moondream
```

`moondream` is needed only for images. If Ollama is not already running in the background, start it with `ollama serve`.

**2. Clone and install**

Windows (PowerShell):

```powershell
git clone https://github.com/SATVIK-PANDEY-MITB/Multimodal_Debate_AI.git
cd Multimodal_Debate_AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:

```bash
git clone https://github.com/SATVIK-PANDEY-MITB/Multimodal_Debate_AI.git
cd Multimodal_Debate_AI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If PowerShell blocks the activation script, skip activation and use `.\.venv\Scripts\python.exe` in place of `python`.

**3. Configure (optional).** The defaults work as they are. To change them, copy the template with `Copy-Item .env.example .env` (Windows) or `cp .env.example .env` (macOS/Linux) and edit it.

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_MODEL` | `llama3` | Text model for the debate |
| `OLLAMA_JUDGE_MODEL` | same as the debate model | Text model for judging and scoring |
| `OLLAMA_VISION_MODEL` | `moondream` | Vision model for images |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama server address |
| `OLLAMA_REQUEST_TIMEOUT` | `180` | Seconds allowed per model call |
| `DEBATE_ROUNDS` | `3` | Default number of rounds (1 to 5) |
| `RETRIEVAL_MODE` | `keyword` | `keyword` or `embedding` |
| `DOCS_DIR`, `LOG_DIR` | `docs`, `logs` | Knowledge base and log folders |
| `WEB_PORT` | `5000` | Web interface port |

Variables set in the shell take priority over `.env`.

## Usage

### Web interface

```bash
python web.py
```

Open <http://127.0.0.1:5000>. The server accepts connections from your own computer only. It has no login, so do not expose it to a network.

### Command line

```bash
python main.py "What is the difference between recursion and iteration?"
python main.py --rounds 1 --model llama3 "Why does binary search need sorted data?"
python main.py --document guide.pdf "What is the late fee?"
python main.py                    # asks for a question
```

Options: `--rounds`, `--model`, `--document`, `--log-dir`. Results go to stdout, progress and errors to stderr, and the exit code is 1 on failure.

### Images

```bash
python main.py cv --image dog.png --mode describe
python main.py cv --image dog.png --mode qa --question "What color is the dog?"
python main.py cv --image dog.png --mode classify
python main.py cv --image chart.png --mode ocr
python main.py cv --image chart.png --mode chart --question "In which month were sales highest?"
```

Any format Pillow can open works. Images are converted to PNG, transparent areas become white, and large images are scaled down to 1600 pixels.

## Your own documents

Use **Attach document** in the web interface or `--document` on the command line. Supported: `.pdf`, `.docx`, `.txt` and `.md`, up to 15 MB in the browser and 400,000 characters of text.

Long documents are split into passages, and the 4 most relevant to the question are given to the agents. You can open them under the result to check the answer. If nothing matches, as with "Summarize this", the beginning of the document is used, so **summaries of long files cover only their first pages**. Scanned PDFs contain images instead of text and cannot be read. The file itself is not stored, but the passages used are saved in the debate log.

## Retrieval

When no document is attached, the agents can use a small shared knowledge base. Put `.txt` files in `docs/` to extend the knowledge base; three short samples are included. The best match is passed to the agents and shown in the results.

- **`keyword`** (default) needs no extra packages. A document counts as relevant when the question names its topic (its file name) or shares at least two meaningful words with it.
- **`embedding`** matches by meaning, using `all-MiniLM-L6-v2`. It installs PyTorch and downloads the model on first use, so it is opt-in: run `pip install -r requirements-embeddings.txt` and set `RETRIEVAL_MODE=embedding`.

When nothing is relevant, no context is added and the agents rely on the model's own knowledge.

## Tests

```bash
python -m unittest discover -s tests -v
```

Model calls are mocked, so Ollama is not needed. The suite covers debate flow and winner selection, malformed model output, connection failures, retrieval, document reading, image handling, the CLI and the web API. It does not measure how good the model's answers are.

## Does debating help?

It did in every run so far, by 1 to 4 answers out of 20. The test asks `llama3` 20 questions with known answers and compares one direct answer with the result of a one-round debate. I ran it on the original version of this project and twice on the current one:

| Version | Single answer | After the debate | Fixed | Broken |
|---|---|---|---|---|
| Original | 11 / 20 | **12 / 20** | 2 | 1 |
| Current, run 1 | 11 / 20 | **13 / 20** | 3 | 1 |
| Current, run 2 | 12 / 20 | **16 / 20** | 4 | 0 |

"Single answer" is the logical agent's opening answer. "Fixed" and "broken" count answers the debate corrected or made wrong.

**This is a good sign, not proof.** With 20 questions, the two runs of the same code already differ by 3 answers, and the original was run only once. Many wrong answers also survive the debate, often with a longer and more confident explanation.

The questions, every answer and the grades are in [evaluation/](evaluation/). Grading uses text patterns, and the published grades were also checked by reading each answer. To repeat it (13 minutes on the laptop mentioned below):

```bash
python evaluation/evaluate.py --rounds 1
```

## Online demo

| | Online demo | Full app on your computer |
|---|---|---|
| Your own questions | No, recorded runs only | Yes |
| Your own documents and images | No, samples only | Yes |
| Needs Ollama | No | Yes |

GitHub Pages can only host static files, and the models need a computer with enough memory, so the [demo](https://satvik-pandey-mitb.github.io/Multimodal_Debate_AI/) replays recorded runs. It uses the same page and scripts as the real app; only the network calls are replaced ([demo/demo.js](demo/demo.js)). `python demo/build.py` builds it into `site/`, which is published on the `gh-pages` branch.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot reach Ollama` | Run `ollama serve`, then check `ollama list` |
| `Model ... is not installed` | Run the `ollama pull` command shown in the message |
| `did not answer within 180 seconds` | Raise `OLLAMA_REQUEST_TIMEOUT`, or use a smaller text model |
| Each request has a two-second delay on Windows | Use `127.0.0.1`, not `localhost`, in `OLLAMA_BASE_URL` |
| `Ollama error (HTTP 400)` about `format` | Update Ollama to 0.5 or newer |
| Port 5000 is in use | Set `WEB_PORT` to another port |

## Limitations

- **Answers, critiques, scores and verdicts can all be wrong.** By default one model plays every role, so its blind spots are shared and the judge is not an independent fact checker.
- The judge sees the two answers in alternating order, but a single verdict can still be affected by position.
- **`moondream` is small and unreliable on charts and dense text.** On the bundled chart it read the title correctly but called a rising line a decline and named July as the best month on an axis that runs from 1 to 5. Try a larger vision model through `OLLAMA_VISION_MODEL` for that kind of image.
- A debate makes roughly 6 to 8 model calls per round, so it is slow on modest hardware. As one data point, two-round debates with `llama3` took between 2.5 and 4.5 minutes on a laptop with a 6 GB RTX 3050.
- Keyword retrieval does not understand synonyms, and files in `docs/` are passed whole, so keep them short.

Possible next steps: a larger evaluation set, full summaries of long documents, and comparing different judge models.

## License

The code is available under the [MIT License](LICENSE): you may use, change and share it if you keep the copyright notice. The models are downloaded separately and have their own terms, such as the [Meta Llama 3 license](https://www.llama.com/llama3/license/).

## About me

**Satvik Pandey**

I built this project to explore how language models behave when they have to defend, criticize and revise their own answers. It brings together multi-agent orchestration, document retrieval, vision models, prompt and output validation, a web interface and automated testing, all on a normal laptop.

- GitHub: [@SATVIK-PANDEY-MITB](https://github.com/SATVIK-PANDEY-MITB)
- Project website: [Multimodal Debate AI demo](https://satvik-pandey-mitb.github.io/Multimodal_Debate_AI/)
- Questions or ideas: [open an issue](https://github.com/SATVIK-PANDEY-MITB/Multimodal_Debate_AI/issues)
