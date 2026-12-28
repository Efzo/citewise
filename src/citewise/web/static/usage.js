// The usage page (/admin/usage): page views and questions over 7, 30 or 90 days.
//
// Talks only to this origin, signed in the same way as the docs library: the GitHub
// session cookie (HttpOnly, never seen here) or the admin token in sessionStorage.
//   GET  /v1/admin/session                 signed in? is GitHub sign-in set up?
//   GET  /v1/admin/usage?days=30&tz=...    the report, by day in this browser's time zone
//   POST /admin/logout                     sign out
// Charts are drawn as plain SVG; every value also shows as text (tooltips and tables).

"use strict";

const TOKEN_KEY = "citewise.adminToken";
const SVG = "http://www.w3.org/2000/svg";

const $ = (selector) => document.querySelector(selector);
const unlockPanel = $("#unlock");
const report = $("#report");
const lockButton = $("#lock");
const tooltip = $("#tooltip");

const timeZone = Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
let days = Number(sessionStorage.getItem("citewise.usageDays")) || 30;
let data = null;
let signedInAs = null;

const SIGN_IN_ERRORS = {
  not_allowed: "That GitHub account isn't allowed to see usage.",
  expired: "The sign-in took too long or was started elsewhere. Try again.",
  cancelled: "Sign-in was cancelled.",
  github: "GitHub didn't complete the sign-in. Try again.",
  not_configured: "GitHub sign-in isn't set up on this site yet. Use the admin token.",
};

const OUTCOMES = {
  answered: "Answered",
  pending_review: "Sent to review",
  declined: "Declined",
  error: "Error",
};

const REASONS = {
  no_passages: "Nothing in the docs to answer from",
  model_unanswerable: "The docs found don't answer it",
  missing_citations: "The draft cited nothing",
  invalid_citations: "The draft cited a passage that doesn't exist",
  unsupported_claims: "A claim its passage doesn't support",
  low_confidence: "Self-check confidence was low",
  check_failed: "The self-check didn't run",
  model_output: "The model's reply was unusable",
};

// Helpers ------------------------------------------------------------------------------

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

function svg(tag, attrs = {}, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

function count(value) {
  return Number(value || 0).toLocaleString();
}

function percent(share) {
  return share === null || share === undefined ? "–" : `${Math.round(share * 100)}%`;
}

function seconds(ms) {
  if (ms === null || ms === undefined) return "–";
  return ms < 10000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms / 1000)} s`;
}

function confidence(value) {
  return value === null || value === undefined ? "–" : value.toFixed(2);
}

function reasonLabel(reason) {
  return REASONS[reason] || reason.replaceAll("_", " ");
}

// Days arrive as YYYY-MM-DD in this browser's time zone; read them as local dates.
function parseDay(day) {
  const [year, month, date] = day.split("-").map(Number);
  return new Date(year, month - 1, date);
}

function dayLabel(day, withWeekday = false) {
  return parseDay(day).toLocaleDateString(undefined, {
    ...(withWeekday ? { weekday: "short" } : {}),
    month: "short",
    day: "numeric",
  });
}

function timeLabel(iso) {
  return new Date(iso).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function api(path) {
  const response = await fetch(path, {
    credentials: "same-origin",
    headers: token() ? { Authorization: `Bearer ${token()}` } : {},
  });
  let body = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    let detail = body?.detail;
    if (Array.isArray(detail)) detail = detail.map((item) => item.msg).join("; ");
    const text = String(detail || `The server answered ${response.status}`);
    throw new ApiError(response.status, text.charAt(0).toUpperCase() + text.slice(1));
  }
  return body;
}

// Signing in --------------------------------------------------------------------------

function showReport(show) {
  report.hidden = !show;
  unlockPanel.hidden = show;
  lockButton.hidden = !show;
  $("#who").textContent = show && signedInAs ? `Signed in as ${signedInAs}` : "";
}

function showSignIn(message) {
  signedInAs = null;
  showReport(false);
  $("#unlock-error").textContent = message || "";
}

$("#token-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const value = $("#token").value.trim();
  if (!value) return;
  sessionStorage.setItem(TOKEN_KEY, value);
  $("#unlock-error").textContent = "";
  showReport(true); // the charts measure their space, so show it before drawing
  try {
    await load();
    $("#token").value = "";
  } catch (error) {
    sessionStorage.removeItem(TOKEN_KEY);
    showSignIn(error.status === 401 ? "That token isn't right." : error.message);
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

// Loading -----------------------------------------------------------------------------

async function load() {
  const params = new URLSearchParams({ days: String(days), tz: timeZone });
  data = await api(`/v1/admin/usage?${params}`);
  render();
}

for (const button of document.querySelectorAll(".range button")) {
  button.addEventListener("click", async () => {
    days = Number(button.dataset.days);
    sessionStorage.setItem("citewise.usageDays", String(days));
    markRange();
    $("#report-error").textContent = "";
    try {
      await load();
    } catch (error) {
      if (error.status === 401) {
        sessionStorage.removeItem(TOKEN_KEY);
        showSignIn("Your sign-in has ended. Sign in again.");
      } else {
        $("#report-error").textContent = error.message;
      }
    }
  });
}

function markRange() {
  for (const button of document.querySelectorAll(".range button")) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.days) === days));
  }
}

// Rendering ---------------------------------------------------------------------------

function render() {
  if (!data) return;
  const { totals } = data;
  $("#usage-meta").textContent =
    `Since ${dayLabel(data.daily[0].day)}, by day in ${data.timezone.replaceAll("_", " ")}`;
  renderTiles(totals);
  renderQuestionsChart();
  renderViewsChart();
  renderDailyTable();
  renderFrameworks();
  renderBars($("#reasons"), data.review_reasons, "No answer went to review in this period.");
  renderQueue();
  renderConfidence();
  $("#errors-section").hidden = data.error_kinds.length === 0;
  renderBars($("#errors"), data.error_kinds, "", "errors");
  renderRecent();
  const tokens = totals.input_tokens + totals.output_tokens;
  const foot = [
    `${count(tokens)} model tokens used (${count(totals.input_tokens)} in, ${count(totals.output_tokens)} out).`,
    totals.rate_limited
      ? `${count(totals.rate_limited)} questions were turned away by the hourly limit.`
      : null,
    `Usage data takes ${count(data.stored_kb)} KB and is kept for ${count(data.keep_days)} days.`,
    data.tracking ? null : "Recording is off (USAGE_TRACKING=false).",
  ];
  $("#usage-foot").textContent = foot.filter(Boolean).join(" ");
}

function tile(label, value, note, tone) {
  return el(
    "div",
    { class: `tile${tone ? ` ${tone}` : ""}` },
    el("span", { class: "tile-label", text: label }),
    el("span", { class: "tile-value", text: value }),
    note ? el("span", { class: "tile-note", text: note }) : null,
  );
}

function renderTiles(totals) {
  $("#tiles").replaceChildren(
    tile("Page views", count(totals.page_views)),
    tile(
      "Questions",
      count(totals.questions),
      totals.questions_per_view !== null
        ? `${totals.questions_per_view.toFixed(2)} per page view`
        : null,
    ),
    tile("Answered directly", percent(totals.answered_share), `${count(totals.answered)} answers`),
    tile("Sent to review", percent(totals.review_share), `${count(totals.sent_to_review)} answers`),
    tile("Median answer time", seconds(totals.median_ms), `95% within ${seconds(totals.p95_ms)}`),
    tile(
      "Errors",
      count(totals.errors),
      totals.questions ? `${percent(totals.errors / totals.questions)} of questions` : null,
      totals.errors ? "bad" : "",
    ),
  );
}

// Bar charts --------------------------------------------------------------------------

// A round number at or above max, with ticks that read well.
function niceMax(max) {
  if (max <= 4) return 4;
  const step = 10 ** Math.floor(Math.log10(max));
  for (const factor of [1, 2, 2.5, 5, 10]) {
    if (step * factor >= max) return step * factor;
  }
  return step * 10;
}

// A bar whose top corners are rounded, anchored on the baseline.
function barPath(x, y, width, height, radius) {
  const r = Math.min(radius, width / 2, height);
  return (
    `M${x},${y + height}V${y + r}Q${x},${y} ${x + r},${y}` +
    `H${x + width - r}Q${x + width},${y} ${x + width},${y + r}V${y + height}Z`
  );
}

function showTooltip(event, title, rows) {
  tooltip.replaceChildren(
    el("strong", { text: title }),
    ...rows.map(([label, value, swatch]) =>
      el(
        "div",
        { class: "row" },
        el("span", {}, swatch ? el("span", { class: `swatch ${swatch}` }) : null, label),
        el("span", { text: value }),
      ),
    ),
  );
  tooltip.hidden = false;
  const box = tooltip.getBoundingClientRect();
  const x = Math.min(event.clientX + 14, window.innerWidth - box.width - 8);
  const y = Math.max(8, event.clientY - box.height - 12);
  tooltip.style.left = `${x}px`;
  tooltip.style.top = `${y}px`;
}

function hideTooltip() {
  tooltip.hidden = true;
}

// columns: [{label, segments: [{value, cls}], tip: [title, rows]}]
function columnChart(container, columns, { tickEvery, emptyText, marker } = {}) {
  const width = Math.max(280, container.clientWidth);
  const height = container.clientHeight;
  const left = 34;
  const bottom = 22;
  const top = 8;
  const plotWidth = width - left;
  const plotHeight = height - bottom - top;
  const total = (column) => column.segments.reduce((sum, part) => sum + part.value, 0);
  const max = Math.max(0, ...columns.map(total));

  if (max === 0 && emptyText) {
    container.replaceChildren(el("div", { class: "chart-empty", text: emptyText }));
    return;
  }
  const top_ = niceMax(max);
  const scale = (value) => (value / top_) * plotHeight;
  const chart = svg("svg", {
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": container.dataset.label || "",
  });

  for (const fraction of [0, 0.5, 1]) {
    const y = top + plotHeight - fraction * plotHeight;
    chart.append(
      svg("line", {
        class: fraction === 0 ? "baseline" : "grid",
        x1: left,
        x2: width,
        y1: y,
        y2: y,
      }),
      svg(
        "text",
        { class: "tick", x: left - 8, y: y + 4, "text-anchor": "end" },
        count(top_ * fraction),
      ),
    );
  }

  const slot = plotWidth / columns.length;
  const gap = Math.min(6, Math.max(2, slot * 0.25));
  const barWidth = Math.max(2, slot - gap);
  columns.forEach((column, index) => {
    const x = left + index * slot + gap / 2;
    let y = top + plotHeight;
    const parts = column.segments.filter((part) => part.value > 0);
    parts.forEach((part, partIndex) => {
      const h = scale(part.value);
      const isTop = partIndex === parts.length - 1;
      // A 2px surface gap between stacked parts.
      const drawn = Math.max(1, h - (isTop ? 0 : 2));
      chart.append(
        svg("path", {
          class: part.cls,
          d: isTop
            ? barPath(x, y - h, barWidth, drawn, 4)
            : `M${x},${y}V${y - drawn}H${x + barWidth}V${y}Z`,
        }),
      );
      y -= h;
    });
    // Label every few days, counted back from today so the newest day is labelled.
    if ((columns.length - 1 - index) % tickEvery === 0 && column.label) {
      chart.append(
        svg(
          "text",
          { class: "tick", x: x + barWidth / 2, y: height - 4, "text-anchor": "middle" },
          column.label,
        ),
      );
    }
    const hit = svg("rect", {
      class: "hit",
      x: left + index * slot,
      y: top,
      width: slot,
      height: plotHeight,
      rx: 2,
    });
    hit.addEventListener("pointermove", (event) => {
      hit.classList.add("active");
      showTooltip(event, ...column.tip);
    });
    hit.addEventListener("pointerleave", () => {
      hit.classList.remove("active");
      hideTooltip();
    });
    chart.append(hit);
  });

  if (marker) {
    const x = left + marker.at * plotWidth;
    chart.append(
      svg("line", { class: "threshold", x1: x, x2: x, y1: top - 4, y2: top + plotHeight }),
      svg(
        "text",
        { class: "threshold-label", x: x + 6, y: top + 8, "text-anchor": "start" },
        marker.label,
      ),
    );
  }
  container.replaceChildren(chart);
}

function tickEvery(length) {
  return length <= 7 ? 1 : length <= 31 ? 7 : 14;
}

function renderQuestionsChart() {
  const container = $("#questions-chart");
  container.dataset.label = "Questions per day, by outcome";
  columnChart(
    container,
    data.daily.map((day) => ({
      label: dayLabel(day.day),
      segments: [
        { value: day.answered, cls: "answered" },
        { value: day.pending_review, cls: "review" },
        { value: day.declined + day.error, cls: "other" },
      ],
      tip: [
        dayLabel(day.day, true),
        [
          ["Answered", count(day.answered), "answered"],
          ["Sent to review", count(day.pending_review), "review"],
          ["Declined", count(day.declined), "other"],
          ["Errors", count(day.error), "other"],
          ["Total", count(day.questions)],
        ],
      ],
    })),
    {
      tickEvery: tickEvery(data.daily.length),
      emptyText: "No questions asked in this period yet.",
    },
  );
}

function renderViewsChart() {
  const container = $("#views-chart");
  container.dataset.label = "Page views per day";
  columnChart(
    container,
    data.daily.map((day) => ({
      label: dayLabel(day.day),
      segments: [{ value: day.page_views, cls: "views" }],
      tip: [
        dayLabel(day.day, true),
        [
          ["Page views", count(day.page_views)],
          ["Questions", count(day.questions)],
        ],
      ],
    })),
    {
      tickEvery: tickEvery(data.daily.length),
      emptyText: "No page views counted in this period yet.",
    },
  );
}

function renderDailyTable() {
  $("#daily-rows").replaceChildren(
    ...[...data.daily]
      .reverse()
      .map((day) =>
        el(
          "tr",
          {},
          el("td", { text: dayLabel(day.day, true) }),
          el("td", { class: "num", text: count(day.page_views) }),
          el("td", { class: "num", text: count(day.questions) }),
          el("td", { class: "num", text: count(day.answered) }),
          el("td", { class: "num", text: count(day.pending_review) }),
          el("td", { class: "num", text: count(day.declined) }),
          el("td", { class: "num", text: count(day.error) }),
        ),
      ),
  );
}

function renderFrameworks() {
  const rows = data.frameworks;
  if (rows.length === 0) {
    $("#framework-rows").replaceChildren(
      el("tr", {}, el("td", { colspan: "8", class: "empty-cell", text: "No questions yet." })),
    );
    return;
  }
  $("#framework-rows").replaceChildren(
    ...rows.map((row) =>
      el(
        "tr",
        {},
        el("td", {}, el("span", { class: "fw-name", text: row.name })),
        el("td", { class: "num", text: count(row.questions) }),
        el("td", { class: "num", text: count(row.answered) }),
        el("td", { class: "num", text: count(row.sent_to_review) }),
        el("td", { class: "num wide", text: count(row.declined) }),
        el("td", { class: "num wide", text: count(row.errors) }),
        el("td", { class: "num", text: confidence(row.avg_confidence) }),
        el("td", { class: "num wide", text: seconds(row.median_ms) }),
      ),
    ),
  );
}

function renderBars(list, rows, emptyText, kind) {
  list.classList.toggle("errors", kind === "errors");
  if (rows.length === 0) {
    list.replaceChildren(
      emptyText ? el("li", {}, el("span", { class: "empty", text: emptyText })) : "",
    );
    return;
  }
  const max = Math.max(...rows.map((row) => row.count));
  list.replaceChildren(
    ...rows.map((row) => {
      const fill = el("span", { class: "bar-fill" });
      fill.style.width = `${(row.count / max) * 100}%`;
      return el(
        "li",
        {},
        el("span", { class: "bar-label", text: reasonLabel(row.reason) }),
        el("span", { class: "bar-count", text: count(row.count) }),
        el("span", { class: "bar-track", "aria-hidden": "true" }, fill),
      );
    }),
  );
}

function renderQueue() {
  const { waiting, approved, edited, rejected } = data.reviews;
  $("#queue").replaceChildren(
    waiting ? el("strong", { text: count(waiting) }) : "No",
    ` ${waiting === 1 ? "answer is" : "answers are"} waiting for a reviewer now. Decided in this period: `,
    el("strong", { text: count(approved) }),
    " approved, ",
    el("strong", { text: count(edited) }),
    " edited, ",
    el("strong", { text: count(rejected) }),
    " rejected.",
  );
}

function renderConfidence() {
  const container = $("#confidence-chart");
  container.dataset.label = "How many answers had each self-check confidence";
  const threshold = data.threshold;
  const checked = data.confidence.reduce((sum, bucket) => sum + bucket.count, 0);
  $("#confidence-note").textContent = checked
    ? `${count(checked)} answers were self-checked. Under ${threshold} goes to a reviewer.`
    : "";
  columnChart(
    container,
    data.confidence.map((bucket) => ({
      label: bucket.low === 0 ? "0" : bucket.low === 0.5 ? "0.5" : bucket.high === 1 ? "0.9–1" : "",
      segments: [
        { value: bucket.count, cls: bucket.high <= threshold + 1e-9 ? "review" : "answered" },
      ],
      tip: [
        `Confidence ${bucket.low.toFixed(1)} to ${bucket.high.toFixed(1)}`,
        [["Answers", count(bucket.count)]],
      ],
    })),
    {
      tickEvery: 1,
      emptyText: "No answers were self-checked in this period yet.",
      marker: { at: threshold, label: `review below ${threshold}` },
    },
  );
}

function renderRecent() {
  if (data.recent.length === 0) {
    $("#recent").replaceChildren(
      el("li", {}, el("span", { class: "empty", text: "No questions yet." })),
    );
    return;
  }
  $("#recent").replaceChildren(
    ...data.recent.map((row) => {
      const details = [];
      if (row.confidence !== null) details.push(`confidence ${confidence(row.confidence)}`);
      details.push(seconds(row.duration_ms));
      const why =
        row.outcome === "pending_review" || row.outcome === "error"
          ? row.reasons.map(reasonLabel).join("; ")
          : "";
      return el(
        "li",
        {},
        el("time", { datetime: row.asked_at, text: timeLabel(row.asked_at) }),
        el("span", { class: "fw", text: row.framework_name }),
        el(
          "span",
          { class: "q" },
          el("span", {
            class: `outcome ${row.outcome}`,
            text: OUTCOMES[row.outcome] || row.outcome,
            title: why || null,
          }),
          row.question || "(no text)",
        ),
        el("span", { class: "detail", text: details.join(" · ") }),
      );
    }),
  );
}

let resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (!report.hidden) {
      renderQuestionsChart();
      renderViewsChart();
      renderConfidence();
    }
  }, 150);
});

// Start -------------------------------------------------------------------------------

async function startPage() {
  markRange();
  const params = new URLSearchParams(location.search);
  const error = params.get("error");
  if (error) history.replaceState(null, "", location.pathname);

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
    showReport(true);
    try {
      await load();
      return;
    } catch (failure) {
      if (failure.status !== 401) {
        $("#report-error").textContent = failure.message;
        return;
      }
      sessionStorage.removeItem(TOKEN_KEY);
    }
  }
  showSignIn(error ? SIGN_IN_ERRORS[error] || "Sign-in didn't work. Try again." : "");
}

startPage();
