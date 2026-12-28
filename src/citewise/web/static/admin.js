// The docs library (/admin): add a framework's docs from a link, or refresh one.
//
// Talks only to this origin. Signing in with GitHub (/admin/login) leaves an HttpOnly
// session cookie that the browser sends with each call; this script never sees it.
// The admin token still works instead, sent as a bearer token and kept in
// sessionStorage, so it's gone when the tab closes.
//   GET  /v1/admin/session      signed in? is GitHub sign-in set up?
//   GET  /v1/admin/database     connect once now: did it work, and if not, why
//   GET  /v1/admin/overview     frameworks, storage and recent jobs
//   POST /v1/admin/index        start a job (a link, or {framework} to refresh)
//   GET  /v1/admin/jobs/{id}    one job's progress, polled while it runs
//   POST /admin/logout          sign out

"use strict";

const TOKEN_KEY = "citewise.adminToken";
const POLL_MS = 3000;

const $ = (selector) => document.querySelector(selector);
const unlockPanel = $("#unlock");
const tokenForm = $("#token-form");
const library = $("#library");
const addForm = $("#add");
const addButton = $("#add-button");
const addError = $("#add-error");
const current = $("#current");
const lockButton = $("#lock");

let overview = null;
let pollTimer = null;
let watchedJob = null;
let signedInAs = null; // the GitHub login, when signed in with GitHub

const SIGN_IN_ERRORS = {
  not_allowed: "That GitHub account isn't allowed to open the library.",
  expired: "The sign-in took too long or was started elsewhere. Try again.",
  cancelled: "Sign-in was cancelled.",
  github: "GitHub didn't complete the sign-in. Try again.",
  not_configured: "GitHub sign-in isn't set up on this site yet. Use the admin token.",
};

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

// Server messages come in lower case without a full stop; show them as sentences.
function sentence(text) {
  const trimmed = String(text || "").trim();
  if (!trimmed) return "";
  const capital = trimmed.charAt(0).toUpperCase() + trimmed.slice(1);
  return /[.!?)]$/.test(capital) ? capital : `${capital}.`;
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
    credentials: "same-origin",
    headers: {
      ...(token() ? { Authorization: `Bearer ${token()}` } : {}),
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

// Signing in ---------------------------------------------------------------------------

function showLibrary(show) {
  library.hidden = !show;
  unlockPanel.hidden = show;
  lockButton.hidden = !show;
  $("#who").textContent = show && signedInAs ? `Signed in as ${signedInAs}` : "";
}

function showSignIn(message) {
  clearTimeout(pollTimer);
  signedInAs = null;
  showLibrary(false);
  $("#unlock-error").textContent = message || "";
}

tokenForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const value = $("#token").value.trim();
  if (!value) return;
  sessionStorage.setItem(TOKEN_KEY, value);
  $("#unlock-error").textContent = "";
  try {
    await refresh();
    showLibrary(true);
    $("#token").value = "";
    checkDatabase();
  } catch (error) {
    if (error.status && error.status !== 401) {
      // Signed in, but the library couldn't load (the database is down, say).
      showLibrary(true);
      $("#token").value = "";
      showLibraryError(sentence(error.message));
      checkDatabase();
      return;
    }
    sessionStorage.removeItem(TOKEN_KEY);
    $("#unlock-error").textContent =
      error.status === 401 ? "That token isn't right." : error.message;
  }
});

lockButton.addEventListener("click", async () => {
  sessionStorage.removeItem(TOKEN_KEY);
  if (signedInAs) {
    try {
      await fetch("/admin/logout", { method: "POST", credentials: "same-origin" });
    } catch {
      // The cookie expires by itself; the page still locks.
    }
  }
  showSignIn();
});

function signInExpired() {
  sessionStorage.removeItem(TOKEN_KEY);
  showSignIn("Your sign-in has ended. Sign in again.");
}

// Database ---------------------------------------------------------------------------

function renderDatabase(check) {
  const panel = $("#db-status");
  panel.replaceChildren();
  panel.hidden = false;
  const where = [
    check.host && `host ${check.host}${check.port ? `:${check.port}` : ""}`,
    check.user && `user ${check.user}`,
    check.database && `database ${check.database}`,
  ]
    .filter(Boolean)
    .join(", ");
  if (check.ok) {
    panel.append(
      el(
        "p",
        { class: "db-head ok" },
        el("strong", { text: "Database: connected." }),
        ` ${where}${check.server_version ? `, Postgres ${check.server_version}` : ""}, ${check.elapsed_ms} ms.`,
      ),
    );
    return;
  }
  panel.append(
    el("p", { class: "db-head bad" }, el("strong", { text: "Database: not connected." }), ` ${check.summary}`),
  );
  if (check.fix) panel.append(el("p", { text: check.fix }));
  if (where) {
    const addresses = check.addresses?.length
      ? ` It tried ${check.addresses.join(", ")}${check.ipv4_only ? " (IPv4 only)" : ""}.`
      : "";
    panel.append(el("p", { class: "db-meta", text: `Tried ${where}.${addresses}` }));
  }
  if (check.error) panel.append(el("code", { text: check.error }));
}

async function checkDatabase() {
  try {
    renderDatabase(await api("/v1/admin/database"));
  } catch (error) {
    if (error.status === 401) return;
    renderDatabase({ ok: false, summary: sentence(error.message), addresses: [] });
  }
}

function showLibraryError(message) {
  const note = $("#library-error");
  note.textContent = message || "";
  note.hidden = !message;
}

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
        el(
          "td",
          { class: "row-actions" },
          button,
          el("button", {
            type: "button",
            class: "small-button quiet",
            "data-remove": framework.key,
            "data-name": framework.name,
            "data-passages": String(framework.indexed_chunks),
            disabled: busy.has(framework.key),
            text: "Remove",
            "aria-label": `Remove ${framework.name}`,
          }),
        ),
      );
    }),
    // Added from a link but never finished: offer to clear them away.
    ...overview.pending.map((source) =>
      el(
        "tr",
        { class: "pending-row" },
        el(
          "td",
          {},
          el("span", { class: "fw-name", text: source.name }),
          el("span", { class: "origin", text: "not in the picker" }),
        ),
        el("td", { class: "source", text: "first index didn't finish" }),
        el("td", { class: "num", text: "–" }),
        el("td", { class: "num", text: "–" }),
        el(
          "td",
          { class: "row-actions" },
          el("button", {
            type: "button",
            class: "small-button quiet",
            "data-remove": source.key,
            "data-name": source.name,
            "data-passages": "0",
            disabled: busy.has(source.key),
            text: "Remove",
            "aria-label": `Remove ${source.name}`,
          }),
        ),
      ),
    ),
  );

  const share = Math.min(1, storage.used_mb / storage.limit_mb);
  $("#storage").classList.toggle("near", storage.near_limit);
  $("#storage-fill").style.width = `${(share * 100).toFixed(1)}%`;
  $("#storage-label").textContent =
    `${Math.round(storage.used_mb)} MB of ${storage.limit_mb} MB in use` +
    (storage.near_limit ? ", nearly full" : "");
  $("#storage").title =
    storage.reusable_mb >= 1
      ? `${Math.round(storage.on_disk_mb)} MB on disk, of which ${Math.round(storage.reusable_mb)} MB was freed by removed pages and is reused first.`
      : `${Math.round(storage.on_disk_mb)} MB on disk.`;

  const note = $("#runner-note");
  const notes = [];
  if (!overview.runner_ready) {
    notes.push(
      "Indexing can't start yet: set GITHUB_DISPATCH_TOKEN in Vercel so this page can start the Index docs workflow.",
    );
  }
  note.hidden = notes.length === 0;
  note.textContent = notes.join(" ");

  $("#max-pages").placeholder = `e.g. ${overview.max_pages_default}`;
  $("#max-pages").max = String(overview.max_pages_limit);
  updateHints();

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
  showLibraryError("");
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
      signInExpired();
      return;
    }
    pollTimer = setTimeout(poll, POLL_MS * 2);
  }
}

function resetForm() {
  for (const id of SUGGESTED_FIELDS) {
    delete $(`#${id}`).dataset.edited;
    $(`#${id}`).classList.remove("suggested");
  }
  suggestFor = "";
  $("#suggest-status").textContent = "";
  setExisting(null);
  updateHints();
}

// Starting jobs ----------------------------------------------------------------------

function defaultPrefix(url) {
  try {
    const path = new URL(url).pathname || "/";
    const segments = path.split("/").filter(Boolean);
    if (segments.length <= 1 && !path.endsWith("/")) return "/";
    return segments.length ? `/${segments[0]}/` : "/";
  } catch {
    return null;
  }
}

function withScheme(url) {
  return /^https?:\/\//i.test(url) ? url : `https://${url}`;
}

// The helper text follows what's typed, so every hint is about these docs.
function updateHints() {
  const url = $("#url").value.trim();
  const name = $("#name").value.trim();
  const prefix = url ? defaultPrefix(withScheme(url)) : null;
  $("#prefix-help").textContent = prefix
    ? `Leave empty to index everything under ${prefix} on that site.`
    : "Leave empty to use the link's first folder.";
  $("#description").placeholder = name
    ? `e.g. ${name}: its API, guides and configuration`
    : "e.g. the framework's API, guides and configuration";
  $("#examples").placeholder = name ? `e.g. How do I get started with ${name}?` : "e.g. How do I read a file?";
  $("#max-pages-help").textContent = `Leave empty for ${overview?.max_pages_default ?? 300}.`;
}

$("#url").addEventListener("input", updateHints);
$("#name").addEventListener("input", () => {
  $("#name").closest(".field").classList.remove("invalid");
  updateHints();
});

// Suggestions from the pasted link ---------------------------------------------------

const SUGGESTED_FIELDS = ["name", "prefix", "language", "description", "examples"];
let suggestTimer = null;
let suggestFor = ""; // the link the current suggestion belongs to
let existing = null; // {key, name, origin} when the link is docs Citewise already has

for (const id of SUGGESTED_FIELDS) {
  $(`#${id}`).addEventListener("input", () => {
    $(`#${id}`).dataset.edited = "1";
    $(`#${id}`).classList.remove("suggested");
  });
}

function looksLikeLink(value) {
  return /^(https?:\/\/)?[\w-]+(\.[\w-]+)+(\/\S*)?$/i.test(value);
}

function fill(id, value) {
  const field = $(`#${id}`);
  if (field.dataset.edited || !value) return;
  field.value = value;
  field.classList.add("suggested");
}

function setExisting(found) {
  existing = found;
  const note = $("#existing-note");
  if (!found) {
    note.hidden = true;
    note.replaceChildren();
    updateButton();
    return;
  }
  note.hidden = false;
  note.replaceChildren(
    "Citewise already has ",
    el("strong", { text: found.name }),
    found.origin === "built-in"
      ? ". Refreshing re-reads its docs repository and updates only the pages that changed."
      : ". Refreshing reads its site again and updates only the pages that changed.",
    el("button", { type: "button", class: "link-button", id: "add-anyway", text: "Add as new docs instead" }),
  );
  $("#add-anyway").addEventListener("click", () => setExisting(null));
  updateButton();
}

function updateButton() {
  const name = $("#name").value.trim();
  addButton.textContent = existing
    ? `Refresh ${existing.name}`
    : name
      ? `Index ${name}`
      : "Index these docs";
  $("#name").required = !existing;
}

function clearSuggestion() {
  for (const id of SUGGESTED_FIELDS) {
    const field = $(`#${id}`);
    if (!field.dataset.edited) field.value = "";
    field.classList.remove("suggested");
  }
  setExisting(null);
}

async function suggestFrom(url) {
  if (url === suggestFor) return;
  suggestFor = url;
  const status = $("#suggest-status");
  status.classList.remove("bad");
  status.textContent = "Reading the page…";
  try {
    const result = await api("/v1/admin/suggest", {
      method: "POST",
      body: JSON.stringify({ url }),
    });
    if ($("#url").value.trim() !== url) return; // the link changed while we read
    if (result.existing && !result.name) {
      status.textContent = "";
      setExisting(result.existing);
      return;
    }
    fill("name", result.name);
    fill("prefix", result.path_prefix);
    fill("language", result.language);
    fill("description", result.description);
    fill("examples", result.examples.join("\n"));
    if (result.description || result.examples.length) $("#more").open = true;
    updateHints();
    setExisting(result.existing);
    status.textContent =
      (result.note ? `${result.note} ` : "") +
      "Filled in from the page. The highlighted boxes are suggestions: change anything before indexing.";
  } catch (error) {
    if (error.status === 401) {
      signInExpired();
      return;
    }
    if ($("#url").value.trim() !== url) return;
    status.classList.add("bad");
    status.textContent = `${sentence(error.message)} You can still fill in the boxes yourself.`;
    suggestFor = "";
  }
}

$("#url").addEventListener("input", () => {
  clearTimeout(suggestTimer);
  const url = $("#url").value.trim();
  if (url !== suggestFor) {
    clearSuggestion();
    suggestFor = "";
    $("#suggest-status").textContent = "";
  }
  if (looksLikeLink(url)) suggestTimer = setTimeout(() => suggestFrom(url), 700);
});
$("#name").addEventListener("input", updateButton);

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
      signInExpired();
    } else {
      addError.textContent = sentence(error.message);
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
    $("#url").focus();
    return;
  }
  if (existing) {
    const started = await start({ framework: existing.key });
    if (started) {
      addForm.reset();
      resetForm();
    }
    return;
  }
  if (!$("#name").value.trim()) {
    addError.textContent = "Type a name for these docs, as it should show in the picker.";
    $("#name").closest(".field").classList.add("invalid");
    $("#name").focus();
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
  if (started) {
    addForm.reset();
    resetForm();
  }
});

$("#frameworks").addEventListener("click", (event) => {
  const remove = event.target.closest("[data-remove]");
  if (remove) {
    removeFramework(remove);
    return;
  }
  const button = event.target.closest("[data-refresh]");
  if (!button) return;
  button.disabled = true;
  button.textContent = "Starting";
  start({ framework: button.dataset.refresh });
});

async function removeFramework(button) {
  const { remove: key, name, passages } = button.dataset;
  const count = Number(passages);
  const what = count ? `its ${formatCount(count)} passages` : "what it stored";
  if (!confirm(`Remove ${name}? This deletes ${what} from the database and takes it out of the picker.`)) {
    return;
  }
  button.disabled = true;
  button.textContent = "Removing";
  addError.textContent = "";
  try {
    const removed = await api(`/v1/admin/frameworks/${encodeURIComponent(key)}`, { method: "DELETE" });
    $("#remove-note").hidden = false;
    $("#remove-note").textContent =
      `Removed ${removed.name}: ${formatCount(removed.documents)} pages and ${formatCount(removed.passages)} passages. ` +
      `${Math.round(removed.storage.used_mb)} MB of ${removed.storage.limit_mb} MB now in use.`;
    await refresh();
  } catch (error) {
    if (error.status === 401) {
      signInExpired();
      return;
    }
    $("#remove-note").hidden = false;
    $("#remove-note").textContent = sentence(error.message);
    if (overview) renderOverview();
  }
}

// Start -------------------------------------------------------------------------------

async function startPage() {
  const params = new URLSearchParams(location.search);
  const error = params.get("error");
  if (error) history.replaceState(null, "", location.pathname); // a reload shouldn't repeat it

  let session = { signed_in: false, github_sign_in: false, login: null };
  try {
    session = await api("/v1/admin/session");
  } catch {
    // Treated as signed out; the token still works.
  }
  $("#github-way").hidden = !session.github_sign_in;
  const tokenWay = $("#token-way");
  tokenWay.classList.toggle("only", !session.github_sign_in);
  if (!session.github_sign_in) tokenWay.open = true;

  if (session.signed_in || token()) {
    signedInAs = session.signed_in ? session.login : null;
    try {
      await refresh();
      showLibrary(true);
      checkDatabase();
      return;
    } catch (error) {
      if (error.status && error.status !== 401) {
        // Signed in, but the library couldn't load (the database is down, say).
        showLibrary(true);
        showLibraryError(sentence(error.message));
        checkDatabase();
        return;
      }
      sessionStorage.removeItem(TOKEN_KEY);
    }
  }
  showSignIn(error ? SIGN_IN_ERRORS[error] || "Sign-in didn't work. Try again." : "");
}

startPage();
