// The docs library (/admin): add a framework's docs from a link, or refresh one.
//
// Talks only to this origin, with the admin token as a bearer token:
//   GET  /v1/admin/overview     frameworks, storage and recent jobs
//   POST /v1/admin/index        start a job (a link, or {framework} to refresh)
//   GET  /v1/admin/jobs/{id}    one job's progress, polled while it runs
// The token is kept in sessionStorage, so it's gone when the tab closes.

"use strict";

const TOKEN_KEY = "citewise.adminToken";
const POLL_MS = 3000;

const $ = (selector) => document.querySelector(selector);
const unlockForm = $("#unlock");
const library = $("#library");
const addForm = $("#add");
const addButton = $("#add-button");
const addError = $("#add-error");
const current = $("#current");
const lockButton = $("#lock");

let overview = null;
let pollTimer = null;
let watchedJob = null;

function token() {
  return sessionStorage.getItem(TOKEN_KEY) || "";
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: {
      Authorization: `Bearer ${token()}`,
      ...(options.body ? { "Content-Type": "application/json" } : {}),
    },
  });
  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }
  if (!response.ok) {
    let detail = data?.detail;
    if (Array.isArray(detail)) detail = detail.map((item) => item.msg).join("; ");
    throw new ApiError(response.status, detail || `The server answered ${response.status}.`);
  }
  return data;
}

// Unlock -----------------------------------------------------------------------------

function showLibrary(show) {
  library.hidden = !show;
  unlockForm.hidden = show;
  lockButton.hidden = !show;
}

unlockForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const value = $("#token").value.trim();
  if (!value) return;
  sessionStorage.setItem(TOKEN_KEY, value);
  $("#unlock-error").textContent = "";
  try {
    await refresh();
    showLibrary(true);
    $("#token").value = "";
  } catch (error) {
    sessionStorage.removeItem(TOKEN_KEY);
    $("#unlock-error").textContent =
      error.status === 401 ? "That token isn't right." : error.message;
  }
});

lockButton.addEventListener("click", () => {
  sessionStorage.removeItem(TOKEN_KEY);
  clearTimeout(pollTimer);
  showLibrary(false);
});

// Overview ---------------------------------------------------------------------------

function formatCount(value) {
  return Number(value || 0).toLocaleString();
}

function isOpen(job) {
  return job.status === "queued" || job.status === "running";
}

function renderOverview() {
  const { frameworks, storage, jobs } = overview;
  for (const framework of frameworks) {
    if (framework.origin === "built-in") builtIn[framework.key] = true;
  }
  const busy = new Set(jobs.filter(isOpen).map((job) => job.framework));

  const body = $("#frameworks");
  body.replaceChildren(
    ...frameworks.map((framework) => {
      const button = el("button", {
        type: "button",
        class: "small-button",
        "data-refresh": framework.key,
        disabled: busy.has(framework.key),
        text: busy.has(framework.key) ? "Indexing" : "Refresh",
        "aria-label": `Refresh ${framework.name}`,
      });
      return el(
        "tr",
        {},
        el(
          "td",
          {},
          el("span", { class: "fw-name", text: framework.name }),
          el("span", {
            class: "origin",
            text: framework.origin === "link" ? "from a link" : "built in",
          }),
        ),
        el("td", { class: "source", title: framework.source, text: framework.source }),
        el("td", { class: "num", text: formatCount(framework.documents) }),
        el("td", { class: "num", text: formatCount(framework.indexed_chunks) }),
        el("td", {}, button),
      );
    }),
  );

  const share = Math.min(1, storage.used_mb / storage.limit_mb);
  $("#storage").classList.toggle("near", storage.near_limit);
  $("#storage-fill").style.width = `${(share * 100).toFixed(1)}%`;
  $("#storage-label").textContent =
    `${Math.round(storage.used_mb)} MB of ${storage.limit_mb} MB` +
    (storage.near_limit ? ", nearly full" : "");

  const note = $("#runner-note");
  const notes = [];
  if (!overview.runner_ready) {
    notes.push(
      "Indexing can't start yet: set GITHUB_DISPATCH_TOKEN in Vercel so this page can start the Index docs workflow.",
    );
  }
  if (overview.pending.length) {
    notes.push(`Not in the picker yet: ${overview.pending.join(", ")}.`);
  }
  note.hidden = notes.length === 0;
  note.textContent = notes.join(" ");

  $("#max-pages").placeholder = String(overview.max_pages_default);
  $("#max-pages").max = String(overview.max_pages_limit);

  const names = Object.fromEntries(frameworks.map((f) => [f.key, f.name]));
  const list = $("#jobs");
  if (!jobs.length) {
    list.replaceChildren(el("li", {}, el("span", { class: "empty", text: "No jobs yet." })));
  } else {
    list.replaceChildren(
      ...jobs.map((job) =>
        el(
          "li",
          {},
          el("time", { datetime: job.created_at, text: formatTime(job.created_at) }),
          el(
            "span",
            { class: "job-kind" },
            `${job.kind === "add" ? "Added" : "Refreshed"} ${names[job.framework] || job.framework}`,
          ),
          el(
            "span",
            { class: job.status === "succeeded" ? "ok" : job.status === "failed" ? "bad" : "" },
            jobSummary(job),
          ),
        ),
      ),
    );
  }

  // On arrival, follow a job that's already running (started earlier or elsewhere).
  const open = jobs.find(isOpen);
  if (open && !watchedJob) watch(open);
}

function formatTime(iso) {
  const date = new Date(iso);
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

function jobSummary(job) {
  if (job.status === "queued") return "Waiting for the background job to start";
  if (job.status === "running") return `Working: ${stageLabel(job)}`;
  return job.message || job.status;
}

async function refresh() {
  overview = await api("/v1/admin/overview");
  renderOverview();
}

// A job in progress ------------------------------------------------------------------

function stageLabel(job) {
  switch (job.stage) {
    case "crawling":
      return "reading the site";
    case "indexing":
      return `indexing pages (${formatCount(job.pages_done)} so far)`;
    case "embedding":
      return `embedding passages (${formatCount(job.chunks_embedded)} of ${formatCount(job.chunks_to_embed)})`;
    default:
      return job.stage;
  }
}

const builtIn = {};

function renderJob(job, name) {
  const order = ["crawling", "indexing", "embedding", "done"];
  const reached = Math.max(0, order.indexOf(job.stage));
  const failed = job.status === "failed";
  const finished = job.status === "succeeded";

  function step(index, title, detail) {
    let state = "";
    if (finished || index < reached) state = "done";
    else if (index === reached && job.status === "running") state = "active";
    else if (index === reached && failed) state = "failed";
    return el("li", { class: `step ${state}` }, el("strong", { text: title }), detail);
  }

  const found = Math.max(job.pages_found, job.pages_done);
  const readDetail =
    job.status === "queued"
      ? "waiting"
      : found
        ? `${formatCount(found)} pages found`
        : "starting";
  const changed = job.kind === "refresh" ? `, ${formatCount(job.pages_changed)} changed` : "";
  const removed = job.pages_removed ? `, ${formatCount(job.pages_removed)} removed` : "";
  const indexDetail = job.pages_done
    ? `${formatCount(job.pages_done)} indexed${changed}${removed}`
    : "waiting";
  const embedded = job.chunks_to_embed
    ? `${formatCount(job.chunks_embedded)} of ${formatCount(job.chunks_to_embed)} passages`
    : finished
      ? "nothing new to embed"
      : "waiting";

  const statusText = {
    queued: overview?.runner === "github" ? "Waiting for GitHub to start it" : "Waiting to start",
    running: "Working",
    succeeded: "Done",
    failed: "Stopped",
  }[job.status];

  const message = [];
  if (job.message) message.push(job.message);
  const messageNode = el("p", { class: "job-message" }, message.join(" "));
  if (job.run_url) {
    messageNode.append(
      message.length ? " " : "",
      el("a", { href: job.run_url, target: "_blank", rel: "noopener", text: "See the run log" }),
    );
  }
  if (finished && job.kind === "add") {
    messageNode.append(" ", el("a", { href: "/", text: `Ask a ${name} question` }));
  }

  current.hidden = false;
  current.replaceChildren(
    el(
      "h2",
      { class: "job-title" },
      `${job.kind === "add" ? "Adding" : "Refreshing"} ${name}`,
      el("span", {
        class: `job-status ${finished ? "ok" : failed ? "bad" : ""}`,
        text: statusText,
      }),
    ),
    el(
      "ol",
      { class: "steps" },
      step(0, job.framework in builtIn ? "Read the docs repository" : "Read the site", readDetail),
      step(1, "Index pages", indexDetail),
      step(2, "Embed passages", embedded),
    ),
    messageNode.childNodes.length ? messageNode : null,
  );
}

function watch(job, name) {
  watchedJob = job;
  const label =
    name || overview?.frameworks.find((f) => f.key === job.framework)?.name || job.framework;
  watchedJob.label = label;
  renderJob(job, label);
  clearTimeout(pollTimer);
  if (isOpen(job)) pollTimer = setTimeout(poll, POLL_MS);
}

async function poll() {
  if (!watchedJob || !token()) return;
  try {
    const job = await api(`/v1/admin/jobs/${watchedJob.id}`);
    job.label = watchedJob.label;
    watchedJob = job;
    renderJob(job, job.label);
    if (isOpen(job)) {
      pollTimer = setTimeout(poll, POLL_MS);
    } else {
      await refresh();
    }
  } catch (error) {
    if (error.status === 401) {
      showLibrary(false);
      return;
    }
    pollTimer = setTimeout(poll, POLL_MS * 2);
  }
}

// Starting jobs ----------------------------------------------------------------------

function defaultPrefix(url) {
  try {
    const path = new URL(url).pathname || "/";
    const segments = path.split("/").filter(Boolean);
    if (segments.length <= 1 && !path.endsWith("/")) return "/";
    return segments.length ? `/${segments[0]}/` : "/";
  } catch {
    return "/en/";
  }
}

function guessName(url) {
  try {
    const host = new URL(url).hostname.replace(/^(www|docs|doc|developer|dev)\./, "");
    const word = host.split(".")[0];
    return word.charAt(0).toUpperCase() + word.slice(1);
  } catch {
    return "Astro";
  }
}

$("#url").addEventListener("input", () => {
  const url = $("#url").value.trim();
  const withScheme = /^https?:\/\//i.test(url) ? url : `https://${url}`;
  $("#prefix").placeholder = defaultPrefix(withScheme);
  $("#name").placeholder = guessName(withScheme);
});

async function start(body) {
  addError.textContent = "";
  addButton.disabled = true;
  try {
    const started = await api("/v1/admin/index", {
      method: "POST",
      body: JSON.stringify(body),
    });
    watch(started.job, started.name);
    await refresh();
    return started;
  } catch (error) {
    if (error.status === 401) {
      showLibrary(false);
      $("#unlock-error").textContent = "Your token was refused. Enter it again.";
    } else {
      addError.textContent = error.message;
      if (overview) renderOverview(); // puts back a Refresh button that was pressed
    }
    return null;
  } finally {
    addButton.disabled = false;
  }
}

addForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const url = $("#url").value.trim();
  if (!url) {
    addError.textContent = "Paste a link to the docs first.";
    return;
  }
  const maxPages = $("#max-pages").value.trim();
  const body = {
    url,
    name: $("#name").value.trim() || null,
    language: $("#language").value.trim(),
    description: $("#description").value.trim(),
    path_prefix: $("#prefix").value.trim() || null,
    max_pages: maxPages ? Number(maxPages) : null,
    examples: $("#examples")
      .value.split("\n")
      .map((line) => line.trim())
      .filter(Boolean)
      .slice(0, 3),
  };
  const started = await start(body);
  if (started) addForm.reset();
});

$("#frameworks").addEventListener("click", (event) => {
  const button = event.target.closest("[data-refresh]");
  if (!button) return;
  button.disabled = true;
  button.textContent = "Starting";
  start({ framework: button.dataset.refresh });
});

// Start -------------------------------------------------------------------------------

if (token()) {
  refresh()
    .then(() => showLibrary(true))
    .catch(() => {
      sessionStorage.removeItem(TOKEN_KEY);
      showLibrary(false);
    });
} else {
  showLibrary(false);
}
