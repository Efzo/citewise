// Citewise question page. Plain JavaScript, no build step, no third-party code.
// Talks only to this origin: POST /v1/ask to ask, GET /v1/ask/{id} to follow a held answer.
// Everything from the server is escaped before it reaches the page.

"use strict";

const STATUS = {
  answered: { label: "Answered", tone: "ok" },
  approved: { label: "Approved by a reviewer", tone: "ok" },
  edited: { label: "Edited by a reviewer", tone: "ok" },
  declined: { label: "Outside FastAPI", tone: "" },
  rejected: { label: "Not sent", tone: "bad" },
  pending_review: { label: "Held for review", tone: "warn" },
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

const form = document.getElementById("ask-form");
const textarea = document.getElementById("question");
const button = document.getElementById("ask-button");
const resultEl = document.getElementById("result");

let pollTimer = null;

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
      html = html.replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (match, group) =>
        group
          .split(",")
          .map((n) => Number(n.trim()))
          .map((n) =>
            citedNumbers.has(n)
              ? `<sup class="cite"><a href="#source-${n}" data-source="${n}" aria-label="Source ${n}">${n}</a></sup>`
              : `<sup class="cite">${n}</sup>`,
          )
          .join(""),
      );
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

function renderMarkdown(text, citedNumbers) {
  const segments = String(text ?? "").split(/```([^\n`]*)\n([\s\S]*?)```/g);
  let html = "";
  for (let i = 0; i < segments.length; i += 3) {
    html += renderBlocks(segments[i], citedNumbers);
    if (i + 2 < segments.length) {
      html += `<pre><code>${escapeHtml(segments[i + 2].replace(/\n$/, ""))}</code></pre>`;
    }
  }
  return html;
}

// Rendering ----------------------------------------------------------------------

function show(html) {
  resultEl.innerHTML = html;
  resultEl.hidden = false;
}

function head(status, question) {
  const meta = STATUS[status] ?? { label: status, tone: "" };
  const asked = question ? `<p class="asked">You asked: ${escapeHtml(question)}</p>` : "<span></span>";
  return `<div class="result-head">${asked}<span class="badge ${meta.tone}">${escapeHtml(meta.label)}</span></div>`;
}

function sourcesHtml(citations) {
  if (!citations.length) return "";
  const items = citations
    .map((c) => {
      const url = safeUrl(c.url);
      const title = escapeHtml(c.title || c.url);
      const link = url
        ? `<a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${title}</a>`
        : title;
      const kind = c.source === "issue" ? "GitHub issue" : "Docs";
      const heading = c.heading && c.heading !== c.title ? `<span>${escapeHtml(c.heading)}</span>` : "";
      return `<li class="source" id="source-${Number(c.number)}">
          <span class="source-number">[${Number(c.number)}]</span>
          <div>${link}<div class="source-meta"><span class="kind">${kind}</span>${heading}</div></div>
        </li>`;
    })
    .join("");
  return `<div class="sources"><h3>Sources</h3><ol>${items}</ol></div>`;
}

function usageHtml(usage) {
  if (!usage?.length) return "";
  const tokens = usage.reduce((sum, u) => sum + (u.input_tokens || 0) + (u.output_tokens || 0), 0);
  const calls = usage.length === 1 ? "1 model call" : `${usage.length} model calls`;
  return `<p class="meta-line">${calls} · ${tokens.toLocaleString()} tokens</p>`;
}

function renderResult(result, question) {
  stopPolling();
  if (result.status === "pending_review") {
    renderPending(result, question);
    return;
  }
  const cited = new Set(result.citations.map((c) => Number(c.number)));
  show(
    head(result.status, question) +
      `<div class="answer">${renderMarkdown(result.answer, cited)}</div>` +
      sourcesHtml(result.citations) +
      usageHtml(result.usage),
  );
}

function renderPending(result, question, note = "") {
  const reasons = result.review_reasons
    .map((r) => `<li>${escapeHtml(REASONS[r] ?? r.replaceAll("_", " "))}</li>`)
    .join("");
  setRunInUrl(result.thread_id);
  show(
    head("pending_review", question) +
      `<div class="notice">
        <p><strong>Citewise drafted an answer but isn't sure enough to show it yet.</strong>
        A person will approve, correct or reject it before it appears here.</p>
        ${reasons ? `<ul>${reasons}</ul>` : ""}
        <p>Keep this page open, or bookmark it and come back later. The link holds your place.</p>
        <p class="run-id">Run ${escapeHtml(result.thread_id)}</p>
      </div>
      <div class="actions">
        <button type="button" class="secondary" id="check-again">Check again</button>
        <span class="asked" id="poll-note">${escapeHtml(note)}</span>
      </div>`,
  );
  document.getElementById("check-again").addEventListener("click", () => checkRun(result.thread_id, question, true));
  startPolling(result.thread_id, question);
}

function renderError(title, detail) {
  stopPolling();
  show(
    `<div class="result-head"><span></span><span class="badge bad">Something went wrong</span></div>
     <div class="notice"><p><strong>${escapeHtml(title)}</strong></p>${detail ? `<p>${escapeHtml(detail)}</p>` : ""}</div>`,
  );
}

function renderLoading(
  message = "Searching the docs and issues, drafting a cited answer and checking it. This can take up to a minute.",
) {
  show(
    `<div class="loading"><span class="spinner" aria-hidden="true"></span><span>${escapeHtml(message)}</span></div>`,
  );
}

// Errors from the API, in plain words ------------------------------------------------

async function describeError(response) {
  let detail = "";
  try {
    const body = await response.json();
    detail = typeof body.detail === "string" ? body.detail : "";
  } catch {
    // not JSON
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
  return [`The server answered with an error (${response.status}).`, detail];
}

// Actions -----------------------------------------------------------------------------

async function ask(question) {
  stopPolling();
  setBusy(true);
  renderLoading();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), ASK_TIMEOUT_MS);
  try {
    const response = await fetch("/v1/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
      signal: controller.signal,
    });
    if (!response.ok) {
      renderError(...(await describeError(response)));
      return;
    }
    renderResult(await response.json(), question);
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
  button.querySelector(".button-label").textContent = busy ? "Asking…" : "Ask";
}

function setRunInUrl(threadId) {
  const url = new URL(window.location.href);
  url.searchParams.set("run", threadId);
  window.history.replaceState(null, "", url);
}

function clearRunFromUrl() {
  const url = new URL(window.location.href);
  if (url.searchParams.has("run")) {
    url.searchParams.delete("run");
    window.history.replaceState(null, "", url);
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

for (const chip of document.querySelectorAll(".chip")) {
  chip.addEventListener("click", () => {
    textarea.value = chip.textContent.trim();
    form.requestSubmit();
  });
}

resultEl.addEventListener("click", (event) => {
  const link = event.target.closest("a[data-source]");
  if (!link) return;
  event.preventDefault();
  const target = document.getElementById(`source-${link.dataset.source}`);
  if (!target) return;
  target.scrollIntoView({ behavior: "smooth", block: "nearest" });
  target.classList.add("flash");
  setTimeout(() => target.classList.remove("flash"), 1600);
});

if (!/Mac|iPhone|iPad/.test(navigator.platform)) {
  const shortcut = document.querySelector(".shortcut");
  if (shortcut) shortcut.textContent = "Ctrl↵";
}

const runFromUrl = new URLSearchParams(window.location.search).get("run");
if (runFromUrl && /^[A-Za-z0-9_-]{1,64}$/.test(runFromUrl)) {
  renderLoading("Looking up that answer…");
  fetch(`/v1/ask/${encodeURIComponent(runFromUrl)}`)
    .then(async (response) => {
      if (!response.ok) {
        renderError(...(await describeError(response)));
        return;
      }
      renderResult(await response.json(), "");
    })
    .catch(() => renderError("Couldn't reach Citewise.", "Check your connection and try again."));
}
