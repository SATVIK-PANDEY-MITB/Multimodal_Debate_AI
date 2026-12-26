"use strict";
/* Turns the normal web interface into a replay of recorded runs.
 *
 * The page and app.js are the same files the real app uses. Only the network layer is
 * replaced: requests to /api and /samples are answered from recordings.json. */
(() => {
  const realFetch = window.fetch.bind(window);
  const recordings = realFetch("recordings.json").then((response) => response.json());
  const reply = (data, status = 200) => new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });
  const wait = (ms, signal) => new Promise((resolve, reject) => {
    const timer = setTimeout(resolve, ms);
    if (signal) signal.addEventListener("abort", () => { clearTimeout(timer); reject(new DOMException("Stopped", "AbortError")); });
  });

  /* Rebuild the event sequence of debate.py from its saved result. */
  function* events(record) {
    const status = (message) => ({ type: "status", message });
    yield [0, { type: "context", sources: record.sources, document: record.document }];
    yield [0, status("Logical agent is writing an opening answer")];
    yield [1500, status("Creative agent is writing an opening answer")];
    yield [1500, { type: "initial", answers: record.initial_answers }];
    yield [0, status("Judge is comparing the opening answers")];
    yield [1500, { type: "opening_verdict", verdict: record.opening_verdict }];
    for (const round of record.rounds) {
      yield [0, status(`Round ${round.round}: critic is reviewing both answers`)];
      yield [1500, status(`Round ${round.round}: refining both answers`)];
      yield [1500, status(`Round ${round.round}: scoring and judging`)];
      yield [1500, { type: "round", ...round }];
    }
    yield [500, { type: "done", result: record, log_path: null, log_error: "Recorded run." }];
  }

  function replay(record, signal) {
    const encoder = new TextEncoder();
    return new Response(new ReadableStream({
      async start(controller) {
        try {
          for (const [delay, event] of events(record)) {
            await wait(delay, signal);
            controller.enqueue(encoder.encode(`${JSON.stringify(event)}\n`));
          }
          controller.close();
        } catch (error) {
          controller.error(error);
        }
      },
    }));
  }

  window.fetch = async (url, options = {}) => {
    const { debates, images } = await recordings;
    if (url.startsWith("/samples/")) return realFetch(url.slice("/samples/".length));
    if (url === "/api/status") {
      return reply({
        online: true, label: "Recorded demo", text_models: ["llama3"], vision_models: ["moondream"],
        text_model: "llama3", text_model_ready: true, vision_model: "moondream", vision_model_ready: true,
        rounds: { default: 2, min: 1, max: 2 }, max_question_chars: 2000,
      });
    }
    if (url === "/api/debates") {
      return reply(debates.map((d, id) => ({ id, question: d.question, timestamp: d.timestamp, winner: d.final.winner, rounds: d.rounds.length })));
    }
    if (url.startsWith("/api/debates/")) return reply(debates[Number(url.split("/").pop())]);
    if (url === "/api/debate") return replay(debates.find((d) => d.question === options.body.get("question")), options.signal);
    if (url === "/api/image") {
      await wait(1200);
      const found = images.find((i) => i.image === options.body.get("image").name && i.mode === options.body.get("mode"));
      return found.error ? reply({ error: found.error }, 502) : reply(found);
    }
    return realFetch(url, options);
  };

  document.addEventListener("DOMContentLoaded", async () => {
    const { debates, images, repository } = await recordings;
    const $ = (id) => document.getElementById(id);

    const banner = document.createElement("p");
    banner.className = "demo-banner";
    const link = Object.assign(document.createElement("a"), { href: repository, textContent: "run the full version on your computer" });
    banner.append("This is a recorded demo. The answers are real output from llama3 and moondream, replayed faster than they were made. To ask your own questions and upload your own files, ", link, ".");
    document.querySelector("main").prepend(banner);

    /* Only recorded inputs can be answered, so nothing here accepts free text. */
    const choose = (debate) => {
      $("question").value = debate.question;
      $("rounds").value = debate.rounds.length;
      $("document-name").textContent = debate.document ? `Document: ${debate.document}` : "";
    };
    $("question").readOnly = true;
    $("rounds").disabled = $("debate-model").disabled = $("image-model").disabled = true;
    /* A copy drops app.js's file picker: here the button attaches the recorded sample. */
    const attach = $("attach").cloneNode(true);
    attach.textContent = "Attach sample PDF";
    attach.addEventListener("click", () => {
      if (!$("back").hidden) $("back").click();
      choose(debates.find((debate) => debate.document));
      $("start").focus();
    });
    $("attach").replaceWith(attach);
    const footer = document.createElement("footer");
    footer.className = "demo-footer";
    const author = Object.assign(document.createElement("a"), { href: repository.slice(0, repository.lastIndexOf("/")), textContent: "Satvik Pandey" });
    const source = Object.assign(document.createElement("a"), { href: repository, textContent: "Source code on GitHub" });
    footer.append("Built by ", author, ". ", source, ".");
    document.querySelector("main").append(footer);

    const examples = document.querySelector(".examples");
    examples.replaceChildren(...debates.map((debate) => {
      const button = Object.assign(document.createElement("button"), { type: "button", className: "plain", textContent: debate.question });
      button.addEventListener("click", () => { choose(debate); $("start").focus(); });
      return button;
    }));
    $("history-list").addEventListener("click", () => setTimeout(() => {
      const opened = debates.find((d) => d.question === $("question").value);
      if (opened) choose(opened);
    }, 100));

    $("drop").classList.add("demo-locked");
    $("image-file").disabled = true;
    $("drop-text").textContent = "Pick one of the samples below";
    $("image-question").readOnly = true;
    let sample = "dog.png";
    const syncQuestion = () => {
      const chart = document.querySelector("[value=chart]");
      chart.disabled = sample !== "chart.png";
      if (chart.disabled && chart.checked) document.querySelector("[value=describe]").click();
      const mode = document.querySelector("[name=mode]:checked").value;
      $("image-question").value = images.find((i) => i.image === sample && i.mode === mode).question;
    };
    document.querySelectorAll("[data-sample]").forEach((b) => b.addEventListener("click", () => { sample = b.dataset.sample; syncQuestion(); }));
    document.querySelectorAll("[name=mode]").forEach((r) => r.addEventListener("change", syncQuestion));

    /* app.js fills the round selector after its status check. */
    const ready = setInterval(() => {
      if (!$("rounds").options.length) return;
      clearInterval(ready);
      choose(debates[0]);
      document.querySelector("[data-sample='dog.png']").click();
    }, 50);
  });
})();
