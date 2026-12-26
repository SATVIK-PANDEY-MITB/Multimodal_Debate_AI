"use strict";

const $ = (id) => document.getElementById(id);
const SIDES = ["logical", "creative"];
const NAMES = { logical: "Logical", creative: "Creative" };
const CRITERIA = ["correctness", "clarity", "confidence"];
const MODE_TITLES = { describe: "Description", ocr: "Text in the image", qa: "Answer", classify: "Image type", chart: "Chart analysis" };

/* Build DOM nodes directly: model output is never inserted as HTML. */
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

function inline(text) {
  return text.split(/(\*\*[^*\n]+\*\*|`[^`\n]+`)/).map((part) => {
    if (/^\*\*.+\*\*$/.test(part)) return el("strong", { textContent: part.slice(2, -2) });
    if (/^`.+`$/.test(part)) return el("code", { textContent: part.slice(1, -1) });
    return part;
  });
}

function prose(text) {
  const box = el("div", { className: "prose" });
  text.split(/```[\w+-]*\n?/).forEach((block, index) => {
    if (index % 2) box.append(el("pre", {}, el("code", { textContent: block.trimEnd() })));
    else block.split(/\n{2,}/).filter((p) => p.trim()).forEach((p) => box.append(el("p", {}, ...inline(p.trim()))));
  });
  return box;
}

function show(id, message) {
  $(id).textContent = message || "";
  $(id).hidden = !message;
}

/* Elapsed time next to the current step, because local models are slow. */
function progress(id) {
  const started = Date.now();
  let message = "";
  const paint = () => {
    const seconds = Math.floor((Date.now() - started) / 1000);
    show(id, `${message} (${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")})`);
  };
  const timer = setInterval(paint, 1000);
  return {
    set(text) { message = text; paint(); },
    stop() { clearInterval(timer); show(id, ""); },
  };
}

/* ---------- Backend status ---------- */

function fillModels(select, models, preferred) {
  const names = models.map((name) => name.replace(/:latest$/, ""));
  if (!names.includes(preferred)) names.unshift(preferred);
  select.replaceChildren(...names.map((name) => el("option", { value: name, textContent: name })));
  select.value = preferred;
}

let configured = false;
async function checkBackend() {
  const badge = $("backend");
  badge.textContent = "Checking Ollama";
  let status;
  try {
    status = await (await fetch("/api/status")).json();
  } catch {
    badge.textContent = "Server stopped";
    badge.classList.add("offline");
    show("notice", "The web server is not responding. Start it again with: python web.py");
    return;
  }
  if (!configured || status.online) {
    const chosen = configured ? [$("debate-model").value, $("image-model").value] : [];
    const short = (name) => name.replace(/:latest$/, "");
    fillModels($("debate-model"), status.text_models, chosen[0] || short(status.text_model));
    fillModels($("image-model"), status.vision_models, chosen[1] || short(status.vision_model));
  }
  if (!configured) {
    for (let n = status.rounds.min; n <= status.rounds.max; n += 1) $("rounds").append(el("option", { textContent: n }));
    $("rounds").value = status.rounds.default;
    $("question").maxLength = $("image-question").maxLength = status.max_question_chars;
    configured = true;
  }
  badge.classList.toggle("offline", !status.online);
  badge.textContent = status.label || (status.online ? "Ollama connected" : "Ollama offline");

  const missing = [];
  if (!status.text_model_ready) missing.push(status.text_model);
  if (!status.vision_model_ready) missing.push(status.vision_model);
  if (!status.online) show("notice", `Ollama is not reachable at ${status.base_url}. Start it with "ollama serve", then select "Ollama offline" above to check again.`);
  else if (missing.length) show("notice", `Not installed: ${missing.join(", ")}. Run ${missing.map((m) => `"ollama pull ${m}"`).join(" and ")}, or choose another model.`);
  else show("notice", "");
}
$("backend").addEventListener("click", checkBackend);

/* ---------- Tabs ---------- */

function selectTab(name) {
  for (const tab of ["debate", "image"]) {
    const active = tab === name;
    $(`tab-${tab}`).setAttribute("aria-selected", active);
    $(`tab-${tab}`).tabIndex = active ? 0 : -1;
    $(`panel-${tab}`).hidden = !active;
  }
}
for (const name of ["debate", "image"]) {
  $(`tab-${name}`).addEventListener("click", () => selectTab(name));
  $(`tab-${name}`).addEventListener("keydown", (event) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    const other = name === "debate" ? "image" : "debate";
    selectTab(other);
    $(`tab-${other}`).focus();
  });
}

/* ---------- Debate ---------- */

const winnerName = (verdict) => verdict
  ? el("strong", { className: `${verdict.winner}-ink`, textContent: NAMES[verdict.winner] })
  : "No usable verdict";

function critiqueView(critique) {
  if (!critique) return el("p", { className: "scores", textContent: "The critic gave no usable review, so this answer was kept unchanged." });
  const list = el("dl");
  for (const [name, comment] of Object.entries(critique)) {
    if (name !== "action_items") list.append(el("dt", { textContent: name[0].toUpperCase() + name.slice(1) }), el("dd", { textContent: comment }));
  }
  const items = critique.action_items.map((item) => el("li", { textContent: item }));
  if (items.length) list.append(el("dt", { textContent: "Requested changes" }), el("dd", {}, el("ul", {}, ...items)));
  return el("details", {}, el("summary", { textContent: "Critique that led to this version" }), list);
}

function stage(title, answers, { critiques, scores, verdict, changed } = {}) {
  const sides = SIDES.map((side) => el("article", { className: `side ${side}` },
    el("h3", { className: `${side}-ink`, textContent: `${NAMES[side]} agent` }),
    prose(answers[side]),
    scores ? el("p", { className: "scores", textContent: CRITERIA.map((c) => `${c[0].toUpperCase() + c.slice(1)} ${scores[side][c]}`).join("   ") }) : null,
    critiques ? critiqueView(critiques[side]) : null));
  const node = el("section", { className: "stage" }, el("h2", { textContent: title }), el("div", { className: "sides" }, ...sides));
  if (verdict !== undefined) node.append(verdictLine(verdict, changed));
  return node;
}

const verdictLine = (verdict, changed) => el("p", { className: "verdict" }, "Judge: ", winnerName(verdict),
  changed ? " (changed its mind)" : "", verdict && verdict.reason ? `. ${verdict.reason}` : "");

function sourcesView(sources, documentName) {
  if (documentName) {
    const start = sources.some((s) => s.method === "beginning of document");
    return el("details", { className: "sources" },
      el("summary", { textContent: `${start ? "Beginning of" : "Passages used from"} ${documentName}` }),
      ...sources.map((s) => el("pre", { textContent: s.text })));
  }
  if (!sources.length) return el("p", { className: "sources", textContent: "No document in the local knowledge base matched, so the agents used only the model's own knowledge." });
  return el("details", { className: "sources" },
    el("summary", { textContent: `Retrieved context: ${sources.map((s) => s.source).join(", ")}` }),
    ...sources.map((s) => el("pre", { textContent: s.text })));
}

function finalView(final) {
  const heading = final.winner
    ? el("h2", {}, "Winner: ", el("span", { className: `${final.winner}-ink`, textContent: NAMES[final.winner] }))
    : el("h2", { textContent: "No decision" });
  return el("section", { className: "final" }, heading,
    el("p", { className: "reason", textContent: final.reason }),
    final.answer ? prose(final.answer) : null);
}

function trackView(record) {
  const total = (round, side) => (round.scores ? `${round.scores[side].total} / 30` : "No score");
  const row = (...cells) => el("tr", {}, ...cells.map((cell) => el("td", {}, cell)));
  return el("table", { className: "track" },
    el("caption", { textContent: "How the debate moved" }),
    el("thead", {}, el("tr", {}, ...["Stage", "Judge favored", "Logical score", "Creative score"].map((t) => el("th", { textContent: t, scope: "col" })))),
    el("tbody", {},
      row("Opening", winnerName(record.opening_verdict), "Not scored", "Not scored"),
      ...record.rounds.map((r) => row(`Round ${r.round}`, winnerName(r.verdict), total(r, "logical"), total(r, "creative")))));
}

async function readEvents(response, handle) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    buffer += decoder.decode(value, { stream: !done });
    const lines = buffer.split("\n");
    buffer = lines.pop();
    lines.filter(Boolean).forEach((line) => handle(JSON.parse(line)));
    if (done) return;
  }
}

const roundStage = (r) => stage(`Round ${r.round}`, r.answers, { critiques: r.critiques, scores: r.scores, verdict: r.verdict, changed: r.winner_changed });
const modelLine = (record) => `Model: ${record.model}.${record.judge_model && record.judge_model !== record.model ? ` Judge: ${record.judge_model}.` : ""}`;

/* ---------- Past debates ---------- */

async function loadHistory() {
  let debates = [];
  try { debates = await (await fetch("/api/debates")).json(); } catch { /* the backend notice covers this */ }
  $("history").hidden = !debates.length;
  $("history-list").replaceChildren(...debates.map((d) => {
    const rounds = `${d.rounds} ${d.rounds === 1 ? "round" : "rounds"}`;
    const button = el("button", { type: "button" },
      el("span", { className: "title", textContent: d.question }),
      el("span", { className: "when", textContent: `${new Date(d.timestamp).toLocaleString()}, ${rounds}, winner: ${NAMES[d.winner] || "none"}` }));
    button.addEventListener("click", () => openDebate(d.id));
    return el("li", {}, button);
  }));
}

async function openDebate(id) {
  show("debate-error", "");
  try {
    const response = await fetch(`/api/debates/${encodeURIComponent(id)}`);
    const record = await response.json();
    if (!response.ok) throw new Error(record.error);
    if (running) return;
    $("question").value = record.question;
    $("debate-empty").hidden = true;
    $("back").hidden = false;
    $("debate-output").replaceChildren(
      finalView(record.final), trackView(record), sourcesView(record.sources, record.document),
      stage("Opening answers", record.initial_answers, { verdict: record.opening_verdict }),
      ...record.rounds.map(roundStage),
      el("p", { className: "meta", textContent: `${modelLine(record)} Saved ${new Date(record.timestamp).toLocaleString()}.` }));
  } catch (error) {
    show("debate-error", error.message);
  }
}

$("back").addEventListener("click", () => {
  $("debate-output").replaceChildren();
  show("debate-error", "");
  $("back").hidden = true;
  $("debate-empty").hidden = false;
  loadHistory();
});

let running = null;
$("stop").addEventListener("click", () => running && running.abort());
document.querySelectorAll(".examples button").forEach((button) => button.addEventListener("click", () => {
  $("question").value = button.textContent;
  $("question").focus();
}));

function setDocument(file) {
  $("document-name").textContent = file ? file.name : "";
  $("document-name").title = file ? file.name : "";
  $("attach").textContent = file ? "Change document" : "Attach document";
  $("detach").hidden = !file;
  if (!file) $("document").value = "";
}
$("attach").addEventListener("click", () => $("document").click());
$("document").addEventListener("change", () => setDocument($("document").files[0]));
$("detach").addEventListener("click", () => setDocument(null));

$("debate-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (running) return;
  const question = $("question").value.trim();
  if (!question) { show("debate-error", "Enter a question first."); return; }

  running = new AbortController();
  $("start").disabled = true;
  $("stop").hidden = false;
  $("back").hidden = true;
  $("debate-empty").hidden = true;
  show("debate-error", "");
  const top = el("div");
  const stages = el("div");
  $("debate-output").replaceChildren(top, stages);
  const step = progress("debate-status");
  step.set("Starting the debate");
  let finished = false;

  const handlers = {
    status: (e) => step.set(e.message),
    context: (e) => stages.append(sourcesView(e.sources, e.document)),
    initial: (e) => stages.append(stage("Opening answers", e.answers)),
    opening_verdict: (e) => stages.lastElementChild.append(verdictLine(e.verdict)),
    round: (e) => stages.append(roundStage(e)),
    done: (e) => {
      finished = true;
      top.append(finalView(e.result.final), trackView(e.result));
      stages.append(el("p", { className: "meta", textContent: `${modelLine(e.result)} ${e.log_error || `Full log: ${e.log_path}`}` }));
    },
    error: (e) => { finished = true; show("debate-error", e.message); },
  };

  try {
    const body = new FormData();
    body.append("question", question);
    body.append("rounds", $("rounds").value);
    body.append("model", $("debate-model").value);
    if ($("document").files[0]) body.append("document", $("document").files[0]);
    const response = await fetch("/api/debate", { method: "POST", body, signal: running.signal });
    if (!response.ok) throw new Error((await response.json()).error);
    await readEvents(response, (e) => handlers[e.type](e));
    if (!finished) throw new Error("The connection closed before the debate finished.");
  } catch (error) {
    if (error.name === "AbortError") show("debate-error", "Debate stopped. The model may still finish the step it was on.");
    else show("debate-error", error instanceof TypeError ? "The web server is not responding. Start it again with: python web.py" : error.message);
  } finally {
    step.stop();
    running = null;
    $("start").disabled = false;
    $("stop").hidden = true;
    $("back").hidden = false;
  }
});

/* ---------- Image ---------- */

let imageFile = null;
function setImage(file) {
  if (!file) return;
  imageFile = file;
  URL.revokeObjectURL($("preview").src);
  $("preview").src = URL.createObjectURL(file);
  $("preview").hidden = false;
  $("drop-text").textContent = file.name;
  $("image-output").replaceChildren();
  show("image-error", "");
}
$("preview").addEventListener("error", () => { $("preview").hidden = true; });
$("image-file").addEventListener("change", (event) => setImage(event.target.files[0]));
for (const type of ["dragover", "dragleave", "drop"]) {
  $("drop").addEventListener(type, (event) => {
    event.preventDefault();
    $("drop").classList.toggle("over", type === "dragover");
    if (type === "drop") setImage(event.dataTransfer.files[0]);
  });
}
document.querySelectorAll("[data-sample]").forEach((button) => button.addEventListener("click", async () => {
  try {
    const blob = await (await fetch(`/samples/${button.dataset.sample}`)).blob();
    setImage(new File([blob], button.dataset.sample, { type: blob.type }));
  } catch {
    show("image-error", "The sample could not be loaded. Is the web server still running?");
  }
}));

const imageMode = () => document.querySelector("[name=mode]:checked").value;
function updateQuestionRow() {
  const mode = imageMode();
  $("image-question-row").hidden = mode !== "qa" && mode !== "chart";
  $("image-question").required = mode === "qa";
  $("image-question-hint").textContent = mode === "chart" ? "(optional)" : "";
}
document.querySelectorAll("[name=mode]").forEach((radio) => radio.addEventListener("change", updateQuestionRow));
updateQuestionRow();

$("image-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!imageFile) { show("image-error", "Choose an image first."); return; }
  const mode = imageMode();
  const body = new FormData();
  body.append("image", imageFile);
  body.append("mode", mode);
  body.append("model", $("image-model").value);
  if (mode === "qa" || mode === "chart") body.append("question", $("image-question").value);

  $("analyze").disabled = true;
  show("image-error", "");
  $("image-output").replaceChildren();
  const step = progress("image-status");
  step.set("The vision model is looking at the image");
  try {
    const response = await fetch("/api/image", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    const text = data.result === "NO_TEXT_FOUND" ? "No readable text was found in this image." : data.result;
    $("image-output").append(el("section", { className: "final" },
      el("h2", { textContent: MODE_TITLES[mode] }), prose(text),
      el("p", { className: "meta", textContent: `Model: ${data.model}. Small vision models often misread text and charts, so check the result.` })));
  } catch (error) {
    show("image-error", error instanceof TypeError ? "The web server is not responding. Start it again with: python web.py" : error.message);
  } finally {
    step.stop();
    $("analyze").disabled = false;
  }
});

checkBackend();
loadHistory();
