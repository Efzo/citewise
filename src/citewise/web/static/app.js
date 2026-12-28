// Citewise question page. Plain JavaScript, no build step, no third-party code.
// Talks only to this origin: GET /v1/frameworks for the picker, POST /v1/ask to ask,
// GET /v1/ask/{id} to follow a held answer, and one POST /v1/usage/view per page load.
// Everything from the server is escaped before it reaches the page.

"use strict";

const STATUS = {
  answered: { label: "Answered", tone: "ok" },
  approved: { label: "Approved by a reviewer", tone: "ok" },
  edited: { label: "Edited by a reviewer", tone: "ok" },
  declined: { label: "Outside this framework", tone: "" },
  rejected: { label: "Not sent", tone: "bad" },
  pending_review: { label: "Held for review", tone: "warn" },
  working: { label: "Working", tone: "" },
};

const REASONS = {
  no_passages: "The search found nothing in the docs or issues to ground an answer.",
  model_unanswerable: "The passages it found don't answer the question.",
  missing_citations: "The draft didn't cite its sources.",
  invalid_citations: "The draft cited a source it wasn't given.",
  unsupported_claims: "The self-check found a claim that no source supports.",
  low_confidence: "The self-check wasn't confident that every claim is supported.",
  check_failed: "The self-check couldn't run, so nobody has vouched for the draft yet.",
};

const POLL_EVERY_MS = 15000;
const POLL_FOR_MS = 10 * 60 * 1000;
const ASK_TIMEOUT_MS = 120000;

// Rough timings for the progress display while the server works. The display
// settles on what actually happened as soon as the answer arrives.
const ESTIMATE = [
  { at: 0, stage: "classify", note: "Reading the question" },
  { at: 1800, stage: "retrieve", note: "Searching docs + issues" },
  { at: 3800, stage: "draft", note: "Writing with citations" },
  { at: 15000, stage: "check", note: "Checking every claim" },
];
const STAGES = ["classify", "retrieve", "draft", "check", "final"];

const form = document.getElementById("ask-form");
const textarea = document.getElementById("question");
const button = document.getElementById("ask-button");
const resultEl = document.getElementById("result");
const pipelineEl = document.getElementById("pipeline");
const frameworkSelect = document.getElementById("framework");
const examplesEl = document.querySelector(".examples");

// Filled from /v1/frameworks; FastAPI is known before that answers.
let frameworks = {
  fastapi: {
    key: "fastapi",
    name: "FastAPI",
    sources: "official docs and closed GitHub issues",
    examples: [...document.querySelectorAll(".chip")].map((chip) => chip.textContent.trim()),
    indexed_chunks: null,
  },
};

function currentFramework() {
  return frameworks[frameworkSelect.value] ?? frameworks.fastapi;
}

const NAMES = {
  fastapi: "FastAPI",
  nestjs: "NestJS",
  nextjs: "Next.js",
  typescript: "TypeScript",
  "spring-boot": "Spring Boot",
  django: "Django",
};

function frameworkName(key) {
  return frameworks[key]?.name ?? NAMES[key] ?? key ?? "this framework";
}

let pollTimer = null;
let estimateTimers = [];

// Escaping and safe links -----------------------------------------------------

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function safeUrl(url) {
  try {
    const parsed = new URL(url, window.location.origin);
    return parsed.protocol === "https:" || parsed.protocol === "http:" ? parsed.href : null;
  } catch {
    return null;
  }
}

function hostOf(url) {
  try {
    return new URL(url).host.replace(/^www\./, "");
  } catch {
    return "";
  }
}

// A small Markdown renderer for answers ------------------------------------------
// Handles what the drafter writes: paragraphs, headings, lists, fenced and inline
// code, bold, links and citation markers like [1] or [1, 3].

function renderInline(text, citedNumbers) {
  const parts = text.split(/(`[^`\n]+`)/g);
  return parts
    .map((part, index) => {
      if (index % 2 === 1) return `<code>${escapeHtml(part.slice(1, -1))}</code>`;
      let html = escapeHtml(part);
      html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      html = html.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (match, label, href) => {
        const url = safeUrl(href.replaceAll("&amp;", "&"));
        return url
          ? `<a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${label}</a>`
          : match;
      });
      // A marker sits against the word before it, and markers that follow each other
      // ("[4][2]" or "[4, 2]") share one superscript with commas between the numbers.
      html = html.replace(/\s+(?=\[\d+(?:\s*,\s*\d+)*\])/g, "");
      html = html.replace(/(?:\[\d+(?:\s*,\s*\d+)*\])+/g, (run) => {
        const numbers = [...new Set(run.match(/\d+/g).map(Number))];
        const links = numbers.map((n) =>
          citedNumbers.has(n)
            ? `<a href="#source-${n}" data-source="${n}" aria-label="Source ${n}">${n}</a>`
            : `<span>${n}</span>`,
        );
        return `<sup class="cite">${links.join('<span class="cite-sep">,</span>')}</sup>`;
      });
      return html;
    })
    .join("");
}

function renderBlocks(text, citedNumbers) {
  const lines = text.split("\n");
  const out = [];
  let paragraph = [];
  let list = null;

  const flushParagraph = () => {
    if (paragraph.length) {
      out.push(`<p>${renderInline(paragraph.join(" "), citedNumbers)}</p>`);
      paragraph = [];
    }
  };
  const flushList = () => {
    if (list) {
      const items = list.items.map((item) => `<li>${renderInline(item, citedNumbers)}</li>`);
      out.push(`<${list.tag}>${items.join("")}</${list.tag}>`);
      list = null;
    }
  };

  for (const raw of lines) {
    const line = raw.trimEnd();
    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    const bullet = line.match(/^\s*[-*]\s+(.*)$/);
    const numbered = line.match(/^\s*\d+[.)]\s+(.*)$/);
    if (!line.trim()) {
      flushParagraph();
      flushList();
    } else if (heading) {
      flushParagraph();
      flushList();
      const tag = heading[1].length <= 2 ? "h3" : "h4";
      out.push(`<${tag}>${renderInline(heading[2], citedNumbers)}</${tag}>`);
    } else if (bullet || numbered) {
      flushParagraph();
      const tag = bullet ? "ul" : "ol";
      if (list && list.tag !== tag) flushList();
      if (!list) list = { tag, items: [] };
      list.items.push((bullet || numbered)[1]);
    } else if (list && /^\s{2,}\S/.test(raw)) {
      list.items[list.items.length - 1] += ` ${line.trim()}`;
    } else {
      flushList();
      paragraph.push(line.trim());
    }
  }
  flushParagraph();
  flushList();
  return out.join("");
}

const ILLUSTRATION = "**Illustration.**";

function codeBlock(code, language) {
  const lang = language ? `<span class="code-lang">${escapeHtml(language)}</span>` : "";
  return `<div class="code"><div class="code-bar">${lang}<button type="button" class="code-copy" data-copy-code>Copy</button></div><pre><code>${escapeHtml(code.replace(/\n$/, ""))}</code></pre></div>`;
}

function renderMarkdown(text, citedNumbers) {
  const segments = String(text ?? "").split(/```([^\n`]*)\n([\s\S]*?)```/g);
  let html = "";
  for (let i = 0; i < segments.length; i += 3) {
    let prose = segments[i];
    const hasCode = i + 2 < segments.length;
    // An example Citewise wrote (not quoted from the docs) comes as a paragraph that
    // starts with the label, then its code block. Show the two together, set apart.
    const labelAt = hasCode ? prose.lastIndexOf(ILLUSTRATION) : -1;
    if (labelAt !== -1 && !prose.slice(labelAt).trim().includes("\n\n")) {
      const note = prose.slice(labelAt + ILLUSTRATION.length).trim();
      html += renderBlocks(prose.slice(0, labelAt), citedNumbers);
      html +=
        `<figure class="illustration"><figcaption><strong>Illustration</strong> ` +
        `${renderInline(note, citedNumbers)}</figcaption>` +
        `${codeBlock(segments[i + 2], segments[i + 1].trim())}</figure>`;
      continue;
    }
    html += renderBlocks(prose, citedNumbers);
    if (hasCode) html += codeBlock(segments[i + 2], segments[i + 1].trim());
  }
  return html;
}

// Pipeline display -------------------------------------------------------------------

function stageEl(name) {
  return pipelineEl.querySelector(`[data-stage="${name}"]`);
}

function setStage(name, state, note) {
  const el = stageEl(name);
  if (!el) return;
  el.classList.remove("active", "done", "flagged", "failed", "skipped");
  if (state) el.classList.add(state);
  el.querySelector("small").textContent = note;
}

function clearEstimate() {
  for (const timer of estimateTimers) clearTimeout(timer);
  estimateTimers = [];
}

function resetPipeline() {
  clearEstimate();
  for (const name of STAGES) setStage(name, "", "Waiting");
  stageEl("final").querySelector("strong").textContent = "Answer";
  pipelineEl.hidden = false;
}

function startEstimate() {
  resetPipeline();
  ESTIMATE.forEach((step, index) => {
    estimateTimers.push(
      setTimeout(() => {
        if (index > 0) setStage(ESTIMATE[index - 1].stage, "done", "Done");
        setStage(step.stage, "active", step.note);
      }, step.at),
    );
  });
}

function percent(confidence) {
  return typeof confidence === "number" ? `${Math.round(confidence * 100)}%` : "";
}

// Sets every stage from the finished (or paused) run.
function settlePipeline(result) {
  clearEstimate();
  pipelineEl.hidden = false;
  const reasons = new Set(result.review_reasons || []);
  const cited = result.citations.length;
  const conf = percent(result.confidence);
  const skip = (...names) => names.forEach((n) => setStage(n, "skipped", "Skipped"));

  if (result.status === "declined") {
    setStage(
      "classify",
      "flagged",
      result.suggested_framework
        ? `Looks like ${frameworkName(result.suggested_framework)}`
        : `Not about ${frameworkName(result.framework)}`,
    );
    skip("retrieve", "draft", "check");
  } else {
    setStage("classify", "done", "In scope");
    if (reasons.has("no_passages")) {
      setStage("retrieve", "flagged", "Nothing found");
      skip("draft", "check");
    } else {
      setStage("retrieve", "done", "Sources found");
      if (reasons.has("model_unanswerable")) {
        setStage("draft", "flagged", "Sources fall short");
        skip("check");
      } else {
        setStage("draft", "done", cited === 1 ? "1 citation" : `${cited} citations`);
        if (reasons.has("check_failed")) setStage("check", "failed", "Couldn't run");
        else if (reasons.has("missing_citations")) setStage("check", "flagged", "No citations");
        else if (reasons.has("invalid_citations")) setStage("check", "flagged", "Bad citation");
        else if (reasons.has("unsupported_claims")) setStage("check", "flagged", "Unsupported claim");
        else if (reasons.has("low_confidence")) setStage("check", "flagged", `Low confidence ${conf}`.trim());
        else setStage("check", "done", conf ? `Confidence ${conf}` : "Passed");
      }
    }
  }

  const finalLabel = stageEl("final").querySelector("strong");
  const finals = {
    answered: ["Answer", "done", "Delivered"],
    approved: ["Review", "done", "Approved"],
    edited: ["Review", "done", "Edited"],
    rejected: ["Review", "failed", "Rejected"],
    declined: ["Answer", "flagged", "Declined"],
    pending_review: ["Review", "flagged", "With a reviewer"],
  };
  const [label, state, note] = finals[result.status] ?? ["Answer", "", result.status];
  finalLabel.textContent = label;
  setStage("final", state, note);
}

// Rendering ----------------------------------------------------------------------

function show(html) {
  resultEl.innerHTML = html;
  resultEl.hidden = false;
}

function head(status, question, framework) {
  const meta = { ...(STATUS[status] ?? { label: status, tone: "" }) };
  if (status === "declined" && framework) meta.label = `Outside ${frameworkName(framework)}`;
  const tag = framework ? `<span class="fw-tag">${escapeHtml(frameworkName(framework))}</span>` : "";
  const asked = question
    ? `<p class="asked"><b>Question</b>${escapeHtml(question)}</p>`
    : `<p class="asked"><b>Shared answer</b></p>`;
  return `<div class="result-head">${asked}<span class="head-right">${tag}<span class="badge ${meta.tone}">${escapeHtml(meta.label)}</span></span></div>`;
}

function sourcesHtml(citations) {
  if (!citations.length) return "";
  const items = citations
    .map((c) => {
      const n = Number(c.number);
      const url = safeUrl(c.url);
      const isIssue = c.source === "issue";
      const heading = c.heading && c.heading !== c.title ? `<span class="source-heading">${escapeHtml(c.heading)}</span>` : "";
      const inner = `
          <span class="source-num">${n}</span>
          <span class="source-kind">
            <span class="kind-tag ${isIssue ? "issue" : "docs"}">${isIssue ? "Issue" : "Docs"}</span>
            <span class="source-host">${escapeHtml(url ? hostOf(url) : "")}</span>
          </span>
          <span class="source-title">${escapeHtml(c.title || c.url)}</span>
          ${heading}`;
      return url
        ? `<li><a class="source-card" id="source-${n}" href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${inner}</a></li>`
        : `<li><div class="source-card" id="source-${n}">${inner}</div></li>`;
    })
    .join("");
  const count = citations.length === 1 ? "1 source" : `${citations.length} sources`;
  return `<aside class="sources" aria-label="Sources"><p class="sources-title"><span>Sources</span><span>${count}</span></p><ol>${items}</ol></aside>`;
}

function statsHtml(result) {
  const conf = percent(result.confidence);
  return conf ? `<span class="stats"><span>confidence <b>${conf}</b></span></span>` : "";
}

function switchHtml(result) {
  const key = result.suggested_framework;
  if (result.status !== "declined" || !key || !frameworks[key]) return "";
  return `<div class="switch-row">
      <button type="button" class="switch-cta" data-switch="${escapeHtml(key)}">
        Ask in ${escapeHtml(frameworkName(key))} <span aria-hidden="true">→</span>
      </button>
      <span class="hint">Switches the picker to ${escapeHtml(frameworkName(key))} and asks again.</span>
    </div>`;
}

function renderResult(result, question, elapsedMs = 0) {
  stopPolling();
  question = question || result.question || "";
  settlePipeline(result);
  setRunInUrl(result.thread_id, result.framework);
  if (result.status === "pending_review") {
    renderPending(result, question);
    return;
  }
  const cited = new Set(result.citations.map((c) => Number(c.number)));
  const sources = sourcesHtml(result.citations);
  show(
    head(result.status, question, result.framework) +
      `<div class="result-body ${sources ? "" : "single"}">
        <div class="answer-col">
          <div class="answer">${renderMarkdown(result.answer, cited)}</div>
          ${switchHtml(result)}
          <div class="answer-tools">
            <button type="button" class="tool" data-copy="answer">Copy answer</button>
            <button type="button" class="tool" data-copy="link">Copy link</button>
            ${statsHtml(result)}
          </div>
        </div>
        ${sources}
      </div>`,
  );
  resultEl.dataset.answer = result.answer ?? "";
  resultEl.dataset.question = question;
}

function renderPending(result, question, note = "") {
  const reasons = result.review_reasons
    .map((r) => `<li>${escapeHtml(REASONS[r] ?? r.replaceAll("_", " "))}</li>`)
    .join("");
  const noDraft = result.review_reasons.some((r) => r === "no_passages" || r === "model_unanswerable");
  const title = noDraft
    ? "Citewise couldn't find a grounded answer, so a person will take a look."
    : "Citewise drafted an answer but won't show it until a person checks it.";
  show(
    head("pending_review", question, result.framework) +
      `<div class="notice">
        <p class="notice-title">${title}</p>
        <p>A reviewer will answer, correct or reject it. This page checks back on its own.</p>
        ${reasons ? `<ul class="reason-list">${reasons}</ul>` : ""}
        <div class="actions">
          <button type="button" class="tool" id="check-again">Check again</button>
          <button type="button" class="tool" data-copy="link">Copy link</button>
          <span class="hint" id="poll-note">${escapeHtml(note || "Bookmark this page to come back later.")}</span>
        </div>
        <p class="run-id">Run ${escapeHtml(result.thread_id)}</p>
      </div>`,
  );
  document
    .getElementById("check-again")
    .addEventListener("click", () => checkRun(result.thread_id, question, true));
  startPolling(result.thread_id, question);
}

function renderError(title, detail) {
  stopPolling();
  clearEstimate();
  pipelineEl.hidden = true;
  show(
    `<div class="result-head"><p class="asked"><b>Error</b></p><span class="badge bad">Something went wrong</span></div>
     <div class="notice"><p class="notice-title">${escapeHtml(title)}</p>${detail ? `<p>${escapeHtml(detail)}</p>` : ""}</div>`,
  );
}

function renderLoading(question, caption, framework) {
  show(
    head("working", question, framework) +
      `<div class="skeleton" aria-busy="true">
        <div class="skeleton-line"></div>
        <div class="skeleton-line"></div>
        <div class="skeleton-line"></div>
        <div class="skeleton-line"></div>
        <p class="skeleton-caption">${escapeHtml(caption)}</p>
      </div>`,
  );
}

// Errors from the API, in plain words ------------------------------------------------

const DATABASE_DOWN = [
  "Citewise can't reach its database right now.",
  "Your question is fine: the problem is on Citewise's side. Please try again in a few minutes.",
];

function showServiceNotice(text) {
  const notice = document.getElementById("service-notice");
  if (!notice) return;
  notice.textContent = text;
  notice.hidden = !text;
}

async function describeError(response) {
  let detail = "";
  let code = "";
  try {
    const body = await response.json();
    detail = typeof body.detail === "string" ? body.detail : "";
    code = typeof body.code === "string" ? body.code : "";
  } catch {
    // not JSON
  }
  if (code === "database_unavailable") {
    showServiceNotice(DATABASE_DOWN.join(" "));
    return DATABASE_DOWN;
  }
  if (response.status === 429) {
    const seconds = Number(response.headers.get("Retry-After")) || 0;
    const wait = seconds > 90 ? `about ${Math.ceil(seconds / 60)} minutes` : "a minute";
    return ["You've asked a lot of questions in a short time.", `Try again in ${wait}.`];
  }
  if (response.status === 422) {
    return ["That question couldn't be sent.", "Questions need between 3 and 2,000 characters."];
  }
  if (response.status === 503) {
    return [
      "Citewise isn't answering questions right now.",
      "Its database or model keys aren't connected on this server yet. Please try again later.",
    ];
  }
  if (response.status === 502) {
    return ["The model sent back a reply Citewise couldn't use.", "Asking again usually works."];
  }
  if (response.status === 404) {
    return ["That run wasn't found.", "The link may be wrong, or the run may have been removed."];
  }
  if (response.status >= 500) {
    return [
      `Citewise ran into a problem on its side (error ${response.status}).`,
      "Your question is fine. Please try again in a minute.",
    ];
  }
  return [`The server answered with an error (${response.status}).`, detail];
}

// Actions -----------------------------------------------------------------------------

async function ask(question) {
  stopPolling();
  setBusy(true);
  startEstimate();
  const framework = currentFramework();
  renderLoading(
    question,
    `Searching the ${framework.name} ${framework.sources}, drafting a cited answer and checking it. This usually takes 15 to 40 seconds.`,
    framework.key,
  );
  resultEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
  const started = performance.now();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), ASK_TIMEOUT_MS);
  try {
    const response = await fetch("/v1/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, framework: framework.key }),
      signal: controller.signal,
    });
    if (!response.ok) {
      renderError(...(await describeError(response)));
      return;
    }
    showServiceNotice("");
    renderResult(await response.json(), question, performance.now() - started);
  } catch (error) {
    if (error.name === "AbortError") {
      renderError("That took too long.", "The server didn't answer within two minutes. Please try again.");
    } else {
      renderError("Couldn't reach Citewise.", "Check your connection and try again.");
    }
  } finally {
    clearTimeout(timer);
    setBusy(false);
  }
}

async function checkRun(threadId, question, manual = false) {
  const note = document.getElementById("poll-note");
  if (manual && note) note.textContent = "Checking…";
  try {
    const response = await fetch(`/v1/ask/${encodeURIComponent(threadId)}`);
    if (!response.ok) {
      if (manual || response.status === 404) renderError(...(await describeError(response)));
      return;
    }
    const result = await response.json();
    if (result.status === "pending_review") {
      const current = document.getElementById("poll-note");
      if (current) current.textContent = `Still with a reviewer as of ${new Date().toLocaleTimeString()}.`;
      return;
    }
    renderResult(result, question);
  } catch {
    if (manual && note) note.textContent = "Couldn't reach Citewise. Try again in a moment.";
  }
}

function startPolling(threadId, question) {
  stopPolling();
  const until = Date.now() + POLL_FOR_MS;
  pollTimer = setInterval(() => {
    if (Date.now() > until) {
      stopPolling();
      return;
    }
    if (document.visibilityState === "visible") checkRun(threadId, question);
  }, POLL_EVERY_MS);
}

function stopPolling() {
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = null;
}

function setBusy(busy) {
  button.disabled = busy;
  button.querySelector(".button-label").textContent = busy ? "Working…" : "Ask";
}

function setRunInUrl(threadId, framework) {
  const url = new URL(window.location.href);
  url.searchParams.set("run", threadId);
  if (framework) url.searchParams.set("fw", framework);
  url.hash = "";
  window.history.replaceState(null, "", url);
}

function clearRunFromUrl() {
  const url = new URL(window.location.href);
  if (url.searchParams.has("run")) {
    url.searchParams.delete("run");
    window.history.replaceState(null, "", url);
  }
}

async function copyText(text, buttonEl) {
  const original = buttonEl.textContent;
  try {
    await navigator.clipboard.writeText(text);
    buttonEl.textContent = "Copied";
  } catch {
    buttonEl.textContent = "Couldn't copy";
  }
  setTimeout(() => {
    buttonEl.textContent = original;
  }, 1500);
}

// Framework picker -----------------------------------------------------------------

function renderExamples(framework) {
  for (const chip of examplesEl.querySelectorAll(".chip")) chip.remove();
  for (const example of framework.examples) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip";
    chip.textContent = example;
    examplesEl.append(chip);
  }
}

function applyFramework(key, { remember = true } = {}) {
  if (!frameworks[key]) key = "fastapi";
  frameworkSelect.value = key;
  const framework = frameworks[key];
  const stat = document.getElementById("index-stat");
  stat.textContent = framework.indexed_chunks
    ? `${Number(framework.indexed_chunks).toLocaleString()} ${framework.name} passages indexed`
    : framework.sources;
  textarea.placeholder = framework.examples.length
    ? `Ask a ${framework.name} question, like “${framework.examples[0]}”`
    : `Ask a ${framework.name} question…`;
  renderExamples(framework);
  if (remember) {
    try {
      localStorage.setItem("citewise.framework", key);
    } catch {
      // storage may be off; the picker still works
    }
    const url = new URL(window.location.href);
    url.searchParams.set("fw", key);
    window.history.replaceState(null, "", url);
  }
}

async function loadFrameworks() {
  try {
    const response = await fetch("/v1/frameworks");
    if (!response.ok) {
      showServiceNotice(
        "Citewise couldn't load its list of frameworks just now, so only FastAPI is shown. Reload the page to try again.",
      );
      return;
    }
    const list = await response.json();
    const databaseDown = response.headers.get("X-Citewise-Database") === "unavailable";
    if (databaseDown) {
      showServiceNotice(
        `${DATABASE_DOWN[0]} Questions can't be answered until it's back. Please try again in a few minutes.`,
      );
    }
    // Offer the frameworks whose docs are indexed; FastAPI stays as the fallback.
    // With the database down the counts are unknown, so every framework is listed.
    const usable = databaseDown
      ? list
      : list.filter((f) => f.indexed_chunks > 0 || f.key === "fastapi");
    frameworks = Object.fromEntries(usable.map((f) => [f.key, f]));
    frameworkSelect.innerHTML = usable
      .map((f) => `<option value="${escapeHtml(f.key)}">${escapeHtml(f.name)}</option>`)
      .join("");
    const line = document.getElementById("frameworks-line");
    if (line && usable.length > 1) {
      const names = usable.map((f) => f.name);
      line.textContent = `Answers from the official docs of ${names.slice(0, -1).join(", ")} and ${names.at(-1)}.`;
    }
  } catch {
    showServiceNotice(
      "Citewise couldn't load its list of frameworks just now, so only FastAPI is shown. Reload the page to try again.",
    );
  }
}

function preferredFramework() {
  const fromUrl = new URLSearchParams(window.location.search).get("fw");
  if (fromUrl) return fromUrl;
  try {
    return localStorage.getItem("citewise.framework") || "fastapi";
  } catch {
    return "fastapi";
  }
}

// Wiring ------------------------------------------------------------------------------

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = textarea.value.trim();
  if (question.length < 3) {
    textarea.focus();
    return;
  }
  clearRunFromUrl();
  ask(question);
});

textarea.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
    event.preventDefault();
    form.requestSubmit();
  }
});

examplesEl.addEventListener("click", (event) => {
  const chip = event.target.closest(".chip");
  if (!chip) return;
  textarea.value = chip.textContent.trim();
  form.requestSubmit();
});

frameworkSelect.addEventListener("change", () => applyFramework(frameworkSelect.value));

resultEl.addEventListener("click", (event) => {
  const switcher = event.target.closest("[data-switch]");
  if (switcher) {
    const question = resultEl.dataset.question || textarea.value.trim();
    applyFramework(switcher.dataset.switch);
    textarea.value = question;
    clearRunFromUrl();
    if (question.length >= 3) ask(question);
    return;
  }
  const copyCode = event.target.closest("[data-copy-code]");
  if (copyCode) {
    copyText(copyCode.closest(".code").querySelector("code").textContent, copyCode);
    return;
  }
  const copy = event.target.closest("[data-copy]");
  if (copy) {
    const text = copy.dataset.copy === "answer" ? resultEl.dataset.answer || "" : window.location.href;
    copyText(text, copy);
    return;
  }
  const link = event.target.closest("a[data-source]");
  if (!link) return;
  event.preventDefault();
  const target = document.getElementById(`source-${link.dataset.source}`);
  if (!target) return;
  target.scrollIntoView({ behavior: "smooth", block: "nearest" });
  target.classList.add("flash");
  setTimeout(() => target.classList.remove("flash"), 1600);
});

// Hovering a citation lights up its source card, and the other way round.
function linkHover(event, on) {
  const cite = event.target.closest("a[data-source]");
  const card = event.target.closest(".source-card");
  const n = cite ? cite.dataset.source : card ? card.id.replace("source-", "") : null;
  if (!n) return;
  document.getElementById(`source-${n}`)?.classList.toggle("hot", on);
  for (const a of resultEl.querySelectorAll(`a[data-source="${n}"]`)) a.classList.toggle("hot", on);
}
resultEl.addEventListener("mouseover", (event) => linkHover(event, true));
resultEl.addEventListener("mouseout", (event) => linkHover(event, false));

if (!/Mac|iPhone|iPad/.test(navigator.platform)) {
  const shortcut = document.querySelector(".shortcut");
  if (shortcut) shortcut.textContent = "Ctrl↵";
}

applyFramework(preferredFramework(), { remember: false });
loadFrameworks().then(() => applyFramework(preferredFramework(), { remember: false }));

const runFromUrl = new URLSearchParams(window.location.search).get("run");
if (runFromUrl && /^[A-Za-z0-9_-]{1,64}$/.test(runFromUrl)) {
  renderLoading("", "Looking up that answer…");
  fetch(`/v1/ask/${encodeURIComponent(runFromUrl)}`)
    .then(async (response) => {
      if (!response.ok) {
        renderError(...(await describeError(response)));
        return;
      }
      const result = await response.json();
      if (frameworks[result.framework]) applyFramework(result.framework, { remember: false });
      renderResult(result, "");
    })
    .catch(() => renderError("Couldn't reach Citewise.", "Check your connection and try again."));
}

// Count this page load for the admin usage page. The beacon carries nothing: no cookie
// is set and nothing about the visitor is stored.
try {
  navigator.sendBeacon?.("/v1/usage/view");
} catch {
  // Counting is optional; the page works the same without it.
}
