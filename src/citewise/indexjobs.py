"""Start and run the background jobs that index docs from a link.

The flow:

1. ``request_index`` (called by the admin API or the CLI) works out whether the
   link is a new framework or one Citewise has, saves the settings and queues a
   job in ``index_jobs``.
2. ``dispatch`` starts it: by default the repository's "Index docs" GitHub Actions
   workflow, which runs ``citewise run-job <id>``. Locally it can run in a thread.
3. ``run_job`` does the work and records progress on the job row as it goes, which
   the admin page polls:

   * crawling/indexing: a framework added from a link is crawled from its site; a
     built-in framework is re-read from its docs repository. Each page is chunked
     and stored; an unchanged page keeps its chunks and embeddings.
   * embedding: only the chunks of new and changed pages are embedded.
   * done: pages that disappeared are removed, and a new framework is marked ready,
     which puts it in the picker.

Storage is checked before the job starts and as it runs. A job stops before the
database passes ``storage_stop_ratio`` of ``storage_limit_mb``.
"""

import logging
import os
import shutil
import threading
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx
import psycopg

from citewise.config import Settings
from citewise.db import connect
from citewise.docsources import (
    DocsSourceRow,
    JobConflict,
    create_job,
    delete_framework_rows,
    get_job,
    get_source,
    is_built_in,
    is_removed,
    known_frameworks,
    list_sources,
    mark_ready,
    match_existing,
    reclaim_space,
    restore_built_in,
    save_source,
    storage_use,
    update_job,
)
from citewise.embeddings import Embedder, get_embedder
from citewise.frameworks import BUILT_IN, FRAMEWORKS, Framework, framework_key
from citewise.ingest import sources
from citewise.ingest.pipeline import IngestReport, embed_pending, ingest_pages, pending_embeddings
from citewise.ingest.store import delete_missing_docs
from citewise.ingest.web import (
    CrawlConfig,
    Crawler,
    CrawlError,
    default_path_prefix,
    normalize_prefix,
    validate_docs_url,
)

log = logging.getLogger(__name__)

# How often (in pages) a running job saves its progress and checks storage.
PROGRESS_EVERY = 10
# Docs crawled from a site join sections shorter than this into their neighbours.
# API references put a heading on every method, and each chunk costs about 20 KB
# to store whatever its length (the embedding, in the table and its index), so
# this cuts a reference like Node.js's from about 7,000 chunks to 4,200.
WEB_MIN_TOKENS = 250
MAX_EXAMPLES = 3


class StorageFull(RuntimeError):
    pass


class DispatchError(RuntimeError):
    pass


@dataclass
class IndexRequest:
    url: str | None = None  # a docs link; None to refresh `framework` as it is
    name: str | None = None
    framework: str | None = None  # refresh this one
    language: str = ""
    description: str = ""
    path_prefix: str | None = None
    max_pages: int | None = None
    examples: list[str] = field(default_factory=list)


@dataclass
class IndexPlan:
    framework: str
    kind: str  # add or refresh
    name: str
    job: dict[str, Any]


def _clean_examples(examples: list[str]) -> list[str]:
    cleaned = [example.strip() for example in examples if example and example.strip()]
    return [example[:200] for example in cleaned][:MAX_EXAMPLES]


def request_index(conn: psycopg.Connection, request: IndexRequest, settings: Settings) -> IndexPlan:
    """Save what to index and queue a job. Raises ValueError for a bad request,
    JobConflict when the framework already has a job running, StorageFull when
    the database is nearly full."""
    storage = storage_use(conn, settings.storage_limit_mb, settings.storage_stop_ratio)
    if storage.near_limit:
        raise StorageFull(
            f"the database is nearly full ({storage.describe()}); free some space or raise "
            "STORAGE_LIMIT_MB after upgrading the plan"
        )
    if request.url is None:
        if not request.framework:
            raise ValueError("give a docs link, or a framework to refresh")
        framework = _framework_to_refresh(conn, request.framework)
        kind = "add" if is_removed(conn, framework.key) else "refresh"
        job = create_job(conn, framework.key, kind)
        return IndexPlan(framework.key, kind, framework.name, job)

    url = validate_docs_url(request.url)
    max_pages = request.max_pages or settings.crawl_max_pages
    if not 1 <= max_pages <= settings.crawl_max_pages_limit:
        raise ValueError(f"max pages must be between 1 and {settings.crawl_max_pages_limit}")
    prefix = normalize_prefix(request.path_prefix or default_path_prefix(url))
    start_path = urlsplit(url).path or "/"
    if not (start_path if start_path.endswith("/") else f"{start_path}/").startswith(prefix):
        raise ValueError(f"the link must be inside the part of the site you index ({prefix})")

    name = (request.name or "").strip()
    existing = match_existing(url, name or None, known_frameworks(conn))
    if existing and is_built_in(existing):
        # A built-in framework is read from its docs repository, which is more
        # faithful than crawling its site, so a link to it refreshes that instead.
        framework = BUILT_IN[existing]
        kind = "add" if is_removed(conn, framework.key) else "refresh"
        job = create_job(conn, framework.key, kind)
        return IndexPlan(framework.key, kind, framework.name, job)

    stored = get_source(conn, existing) if existing else None
    if not name:
        if stored is None:
            raise ValueError("give the framework a name, like Astro or Pydantic")
        name = stored.name
    key = stored.key if stored else framework_key(name)
    if not key:
        raise ValueError("the name needs at least one letter or digit")
    if len(name) > 60:
        raise ValueError("keep the name under 60 characters")
    source = DocsSourceRow(
        key=key,
        name=name,
        language=request.language.strip()[:40] or (stored.language if stored else ""),
        scope=request.description.strip()[:300] or (stored.scope if stored else ""),
        start_url=url,
        path_prefix=prefix,
        max_pages=max_pages,
        examples=_clean_examples(request.examples) or (stored.examples if stored else []),
        ready_at=stored.ready_at if stored else None,
    )
    kind = "refresh" if stored and stored.ready_at else "add"
    with conn.transaction():
        save_source(conn, source)
        job = create_job(conn, key, kind)
    return IndexPlan(key, kind, name, job)


def _framework_to_refresh(conn: psycopg.Connection, key: str) -> Framework:
    if is_built_in(key):
        return BUILT_IN[key]
    source = get_source(conn, key)
    if source is None:
        known = ", ".join([*BUILT_IN, *(s.key for s in list_sources(conn))])
        raise ValueError(f"unknown framework {key!r}; choose one of: {known}")
    return source.framework()


# Starting a job ---------------------------------------------------------------------------


def dispatch(job_id: int, settings: Settings) -> None:
    """Start a queued job with the configured runner."""
    if settings.index_runner == "inline":
        thread = threading.Thread(
            target=run_job_safely, args=(job_id, settings), name=f"index-job-{job_id}", daemon=True
        )
        thread.start()
        return
    token = settings.github_dispatch_token
    if token is None:
        raise DispatchError(
            "GITHUB_DISPATCH_TOKEN isn't set, so the background job can't be started"
        )
    url = (
        f"https://api.github.com/repos/{settings.index_github_repo}/actions/workflows/"
        f"{settings.index_workflow}/dispatches"
    )
    try:
        response = httpx.post(
            url,
            json={"ref": settings.index_workflow_ref, "inputs": {"job_id": str(job_id)}},
            headers={
                "Authorization": f"Bearer {token.get_secret_value()}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout=15,
        )
    except httpx.HTTPError as error:
        raise DispatchError(f"couldn't reach GitHub to start the job ({error})") from error
    if response.status_code not in (200, 201, 204):
        try:
            detail = str(response.json().get("message", ""))
        except ValueError:
            detail = ""
        raise DispatchError(_dispatch_advice(response.status_code, detail, settings))


def _dispatch_advice(status: int, detail: str, settings: Settings) -> str:
    """Say what to fix when GitHub won't start the workflow."""
    repo, workflow, ref = (
        settings.index_github_repo,
        settings.index_workflow,
        settings.index_workflow_ref,
    )
    said = f" (GitHub said: {status} {detail})".rstrip() if detail else f" ({status})"
    if status == 401:
        hint = (
            "GITHUB_DISPATCH_TOKEN was refused: it's mistyped, expired or revoked. Make a new "
            "one and update it in Vercel"
        )
    elif status == 403:
        hint = (
            f"GITHUB_DISPATCH_TOKEN can't start workflows in {repo}. Edit the token on GitHub so "
            f"its repository access includes {repo} and its Actions permission is 'Read and "
            "write', then redeploy on Vercel if you changed the value"
        )
    elif status == 404:
        hint = (
            f"GitHub can't find the workflow {workflow} in {repo}. Check that the token can see "
            f"{repo}, that INDEX_GITHUB_REPO is right, and that .github/workflows/{workflow} is on "
            f"the {ref} branch"
        )
    elif status == 422:
        hint = (
            f"GitHub won't start {workflow} on {ref}: the branch must exist and the workflow on it "
            "must have a workflow_dispatch trigger with a job_id input"
        )
    else:
        hint = "GitHub refused to start the indexing workflow"
    return hint + said


# Running a job ------------------------------------------------------------------------------


def _run_url() -> str | None:
    if os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("GITHUB_RUN_ID"):
        server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
        repository, run_id = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_RUN_ID"]
        return f"{server}/{repository}/actions/runs/{run_id}"
    return None


class JobRunner:
    def __init__(
        self,
        conn: psycopg.Connection,
        job_id: int,
        settings: Settings,
        embedder: Embedder,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.conn = conn
        self.job_id = job_id
        self.settings = settings
        self.embedder = embedder
        self.http_client = http_client
        self.notes: list[str] = []

    def progress(self, **fields: Any) -> None:
        update_job(self.conn, self.job_id, **fields)

    def check_storage(self) -> None:
        storage = storage_use(
            self.conn, self.settings.storage_limit_mb, self.settings.storage_stop_ratio
        )
        if storage.near_limit:
            raise StorageFull(f"stopped to stay under the storage limit ({storage.describe()})")

    def run(self) -> dict[str, Any]:
        job = get_job(self.conn, self.job_id)
        if job is None:
            raise ValueError(f"no index job {self.job_id}")
        if job["status"] != "queued":
            raise ValueError(f"job {self.job_id} is {job['status']}, not queued")
        key = job["framework"]
        self.progress(status="running", stage="crawling", run_url=_run_url())
        try:
            self.check_storage()
            framework, report = self.index(key)
            self.progress(
                pages_done=report.pages,
                pages_changed=report.changed,
                pages_removed=report.removed,
            )
            self.embed(framework)
            self.finish(framework, report)
        except Exception as error:
            message = (
                str(error)
                if isinstance(error, StorageFull | CrawlError | ValueError)
                else f"{type(error).__name__}: {error}"
            )
            self.fail(key, job["kind"], message[:500])
            raise
        return get_job(self.conn, self.job_id)

    def index(self, key: str) -> tuple[Framework, IngestReport]:
        def on_page(report: IngestReport) -> None:
            if report.pages % PROGRESS_EVERY == 0:
                self.progress(
                    stage="indexing",
                    pages_done=report.pages,
                    pages_changed=report.changed,
                    pages_found=max(report.pages, found()),
                )
                self.check_storage()

        if is_built_in(key):
            framework = BUILT_IN[key]
            found = lambda: 0  # noqa: E731
            repo_root, commit = sources.checkout(framework)
            try:
                self.progress(stage="indexing")
                report = ingest_pages(
                    self.conn,
                    sources.iter_pages(repo_root, framework),
                    framework=framework,
                    metadata={"commit": commit, "repo": framework.docs.describe},
                    on_page=on_page,
                )
            finally:
                shutil.rmtree(repo_root, ignore_errors=True)
            return framework, report

        source = get_source(self.conn, key)
        if source is None:
            raise ValueError(f"no docs source saved for {key}")
        framework = source.framework()
        crawler = Crawler(
            CrawlConfig(
                start_url=source.start_url,
                path_prefix=source.path_prefix,
                max_pages=source.max_pages,
                delay_seconds=self.settings.crawl_delay_seconds,
            ),
            client=self.http_client,
        )
        found = lambda: crawler.stats.found  # noqa: E731
        try:
            pages = crawler.pages()
            report = ingest_pages(
                self.conn,
                pages,
                framework=framework,
                metadata={"site": framework.docs.describe},
                min_tokens=WEB_MIN_TOKENS,
                prune=False,
                on_page=on_page,
            )
        finally:
            crawler.close()
        stats = crawler.stats
        if report.pages == 0:
            raise CrawlError(
                "no documentation pages were found at that link; check the link and the "
                "part of the site to index"
            )
        if stats.truncated:
            self.notes.append(
                f"indexed the first {source.max_pages} of {stats.found} pages; raise max pages "
                "to index more"
            )
        self.notes.extend(stats.notes)
        # Remove pages that are gone, unless the crawl looks broken: a site that
        # suddenly shows far fewer pages is more likely failing than shrinking.
        existing = self.conn.execute(
            "SELECT count(*) AS n FROM documents WHERE framework = %s AND source = 'docs'",
            (key,),
        ).fetchone()["n"]
        if report.pages < existing * 0.5:
            self.notes.append(
                f"kept {existing - report.pages} pages this crawl didn't reach, since it found "
                "far fewer than last time"
            )
        else:
            report.removed = delete_missing_docs(self.conn, report.seen, framework=key)
            if report.removed:
                reclaim_space(self.conn)
        self.progress(pages_found=max(stats.found, report.pages))
        return framework, report

    def embed(self, framework: Framework) -> None:
        total = pending_embeddings(self.conn, self.embedder, framework.key)
        self.progress(stage="embedding", chunks_to_embed=total, chunks_embedded=0)
        batches = 0

        def on_batch(done: int) -> None:
            nonlocal batches
            batches += 1
            self.progress(chunks_embedded=done)
            if batches % 10 == 0:
                self.check_storage()

        embed_pending(self.conn, self.embedder, framework=framework.key, on_batch=on_batch)

    def finish(self, framework: Framework, report: IngestReport) -> None:
        if not framework.added_from_link:
            restore_built_in(self.conn, framework.key)  # in case it had been removed
        if framework.added_from_link:
            mark_ready(self.conn, framework.key)
        FRAMEWORKS.refresh()
        summary = (
            f"{report.pages} pages read: {report.results['inserted']} new, "
            f"{report.results['updated']} changed, {report.results['unchanged']} unchanged"
        )
        if report.removed:
            summary += f", {report.removed} removed"
        message = "; ".join([summary, *self.notes])
        self.progress(
            status="succeeded",
            stage="done",
            pages_done=report.pages,
            pages_changed=report.changed,
            pages_removed=report.removed,
            message=message[:1000],
        )

    def fail(self, key: str, kind: str, message: str) -> None:
        try:
            if kind == "add":
                source = get_source(self.conn, key)
                if source is not None and source.ready_at is None:
                    removed = delete_framework_rows(self.conn, key)
                    if removed:
                        message += f" (removed the {removed} pages it had stored)"
                        reclaim_space(self.conn)
            self.progress(status="failed", message=message[:1000])
        except psycopg.Error:
            log.exception("could not record job %s as failed", self.job_id)


def run_job(
    job_id: int,
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    database_url = settings.require_database_url()
    embedder = embedder or get_embedder(settings)
    with connect(database_url) as conn:
        return JobRunner(conn, job_id, settings, embedder, http_client).run()


def run_job_safely(job_id: int, settings: Settings) -> None:
    """For the inline runner: errors are already recorded on the job row."""
    try:
        run_job(job_id, settings)
    except Exception:
        log.exception("index job %s failed", job_id)


def mark_failed(job_id: int, settings: Settings, message: str) -> None:
    """Record a job as failed from outside (the workflow's clean-up step)."""
    with connect(settings.require_database_url()) as conn:
        job = get_job(conn, job_id)
        if job is None or job["status"] not in ("queued", "running"):
            return
        JobRunner(conn, job_id, settings, embedder=None).fail(  # type: ignore[arg-type]
            job["framework"], job["kind"], message
        )


__all__ = [
    "DispatchError",
    "IndexRequest",
    "JobConflict",
    "StorageFull",
    "dispatch",
    "request_index",
    "run_job",
]
