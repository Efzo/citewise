"""Command line entry point: ``citewise <command>``."""

import argparse
import logging
import shutil
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import httpx
import psycopg

from citewise.agent import (
    AgentService,
    InvalidDecision,
    PostgresReviewStore,
    ReviewAlreadyDecided,
    ReviewDecision,
    ReviewNotFound,
    RunResult,
)
from citewise.agent.runtime import build_agent_service
from citewise.config import get_settings
from citewise.db import apply_migrations, connect, open_pool
from citewise.docsources import (
    JobConflict,
    install_registry_loader,
    list_jobs,
    reclaim_space,
    remove_framework,
    shrink_space,
    storage_use,
)
from citewise.embeddings import get_embedder
from citewise.frameworks import BUILT_IN, DEFAULT_FRAMEWORK, FRAMEWORKS, get_framework
from citewise.indexjobs import IndexRequest, StorageFull, mark_failed, request_index, run_job
from citewise.ingest import sources
from citewise.ingest.issues import GitHubClient
from citewise.ingest.pipeline import embed_pending, ingest_docs, ingest_issues
from citewise.retrieval import hybrid_search


def cmd_migrate(args: argparse.Namespace) -> None:
    applied = apply_migrations(get_settings().require_database_url())
    print(f"applied: {', '.join(applied)}" if applied else "database is up to date")


def cmd_ingest_docs(args: argparse.Namespace) -> None:
    settings = get_settings()
    keys = list(BUILT_IN) if args.framework == "all" else [args.framework]
    if args.path and len(keys) > 1:
        raise ValueError("--path needs a single --framework")
    database_url = settings.require_database_url()
    for key in keys:
        framework = get_framework(key)
        if framework.added_from_link:
            raise ValueError(f"{framework.name} was added from a link; use refresh-docs {key}")
        cleanup = None
        if args.path:
            repo_root, commit = Path(args.path), None
        else:
            ref = args.ref or framework.docs.ref
            print(f"{framework.name}: cloning docs from {framework.docs.repo}@{ref} ...")
            repo_root, commit = sources.checkout(framework, ref)
            cleanup = repo_root
        try:
            with connect(database_url) as conn:
                report = ingest_docs(conn, repo_root, framework=framework, commit=commit)
            print(f"{framework.name} docs: {report}")
        finally:
            if cleanup:
                shutil.rmtree(cleanup, ignore_errors=True)


def cmd_ingest_issues(args: argparse.Namespace) -> None:
    settings = get_settings()
    token = settings.github_token.get_secret_value() if settings.github_token else None
    since = datetime.fromisoformat(args.since) if args.since else None
    with (
        GitHubClient(settings.fastapi_repo, token) as client,
        connect(settings.require_database_url()) as conn,
    ):
        report = ingest_issues(
            conn,
            client,
            max_issues=args.max_issues,
            since=since,
            include_not_planned=args.include_not_planned,
        )
    print(f"issues: {report}")


def cmd_embed(args: argparse.Namespace) -> None:
    settings = get_settings()
    embedder = get_embedder(settings)
    with connect(settings.require_database_url()) as conn:
        count = embed_pending(conn, embedder, batch_size=args.batch_size, limit=args.limit)
    print(f"embedded {count} chunks with {embedder.model}")


def cmd_search(args: argparse.Namespace) -> None:
    settings = get_settings()
    [embedding] = get_embedder(settings).embed([args.query])
    with connect(settings.require_database_url()) as conn:
        hits = hybrid_search(
            conn,
            args.query,
            embedding,
            limit=args.limit,
            source=args.source,
            framework=args.framework,
        )
    for rank, hit in enumerate(hits, start=1):
        print(
            f"{rank:>2}. [{hit.source}] {hit.heading or hit.title}\n"
            f"    {hit.citation_url}\n"
            f"    score={hit.score:.4f} vector_rank={hit.vector_rank} "
            f"keyword_rank={hit.keyword_rank}"
        )


def cmd_stats(args: argparse.Namespace) -> None:
    with connect(get_settings().require_database_url()) as conn:
        rows = conn.execute(
            """
            SELECT d.framework, d.source, count(DISTINCT d.id) AS documents,
                   count(c.id) AS chunks, count(c.embedding) AS embedded
            FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
            GROUP BY d.framework, d.source ORDER BY d.framework, d.source
            """
        ).fetchall()
    for row in rows:
        print(
            f"{row['framework']:<12} {row['source']:<6} documents={row['documents']} "
            f"chunks={row['chunks']} embedded={row['embedded']}"
        )


def _with_agent(job: Callable[[AgentService], None]) -> None:
    settings = get_settings()
    with open_pool(settings.require_database_url(), max_size=2) as pool:
        job(build_agent_service(settings, pool))


def _print_result(result: RunResult) -> None:
    print(f"status: {result.status}   thread: {result.thread_id}")
    if result.review_reasons:
        print(f"review reasons: {', '.join(result.review_reasons)}")
    if result.answer:
        print(f"\n{result.answer}\n")
    for citation in result.citations:
        print(f"[{citation['number']}] {citation['heading'] or citation['title']}")
        print(f"    {citation['url']}")
    tokens = sum(row["input_tokens"] + row["output_tokens"] for row in result.usage)
    print(f"\nmodel calls: {len(result.usage)}, tokens: {tokens}")


def cmd_ask(args: argparse.Namespace) -> None:
    _with_agent(lambda agent: _print_result(agent.ask(args.question, args.framework)))


def code_kind(answer: str) -> str:
    """How an answer shows code: quoted from the docs, an illustration, or none."""
    if "**Illustration.**" in answer:
        return "illustration"
    return "docs code" if "```" in answer else "no code"


def cmd_examples(args: argparse.Namespace) -> None:
    """Ask each framework's example questions and show how the self-check judged them."""
    keys = list(FRAMEWORKS) if args.framework == "all" else [args.framework]

    def run(agent: AgentService) -> None:
        held = 0
        total = 0
        for key in keys:
            for question in FRAMEWORKS[key].examples[: args.limit]:
                result = agent.ask(question, key)
                total += 1
                held += result.status == "pending_review"
                confidence = "-" if result.confidence is None else f"{result.confidence:.2f}"
                reasons = ", ".join(result.review_reasons) or "-"
                code = code_kind(result.answer or "")
                print(
                    f"{key:<12} {result.status:<15} conf={confidence:<5} {code:<12} "
                    f"{reasons:<20} {question}"
                )
        print(f"\n{total - held} of {total} answered without review")

    _with_agent(run)


def cmd_frameworks(args: argparse.Namespace) -> None:
    for framework in FRAMEWORKS.values():
        origin = "link" if framework.added_from_link else "built-in"
        print(f"{framework.key:<14} {framework.name:<16} {origin:<8} {framework.docs.describe}")


def _index_now(request: IndexRequest, args: argparse.Namespace) -> None:
    """Queue an index job and run it here, printing where it ends up."""
    settings = get_settings()
    with connect(settings.require_database_url()) as conn:
        try:
            plan = request_index(conn, request, settings)
        except JobConflict as error:
            raise RuntimeError(f"{error} is already being indexed") from error
        except StorageFull as error:
            raise RuntimeError(str(error)) from error
    verb = "Refreshing" if plan.kind == "refresh" else "Adding"
    print(f"{verb} {plan.name} (job {plan.job['id']}) ...")
    if args.queue_only:
        print("queued; start it with `citewise run-job` or the Index docs workflow")
        return
    job = run_job(plan.job["id"], settings)
    print(f"{plan.name}: {job['message']}")


def cmd_add_docs(args: argparse.Namespace) -> None:
    _index_now(
        IndexRequest(
            url=args.url,
            name=args.name,
            language=args.language or "",
            description=args.description or "",
            path_prefix=args.prefix,
            max_pages=args.max_pages,
            examples=args.example or [],
        ),
        args,
    )


def cmd_refresh_docs(args: argparse.Namespace) -> None:
    _index_now(IndexRequest(framework=args.framework), args)


def cmd_run_job(args: argparse.Namespace) -> None:
    settings = get_settings()
    if args.fail:
        mark_failed(args.job_id, settings, args.fail)
        return
    job = run_job(args.job_id, settings)
    print(f"job {job['id']} {job['status']}: {job['message']}")


def cmd_remove_docs(args: argparse.Namespace) -> None:
    settings = get_settings()
    with connect(settings.require_database_url()) as conn:
        before = storage_use(conn, settings.storage_limit_mb, settings.storage_stop_ratio)
        if not args.yes:
            answer = input(f"Delete every page and passage of {args.framework}? [y/N] ")
            if answer.strip().lower() not in ("y", "yes"):
                print("nothing removed")
                return
        try:
            removal = remove_framework(conn, args.framework)
        except JobConflict as error:
            raise RuntimeError(f"{error} is being indexed; wait for that job to end") from error
        print(f"removed {removal.name}: {removal.documents} pages, {removal.chunks} passages")
        _shrink(conn, settings)
        after = storage_use(conn, settings.storage_limit_mb, settings.storage_stop_ratio)
    print(f"storage before: {before.describe()}")
    print(f"storage after:  {after.describe()}")


def _shrink(conn, settings) -> None:
    print("giving the freed space back (VACUUM, then rebuilding the search indexes) ...")
    print("answers may be slower for a minute or two while the indexes rebuild")
    result = shrink_space(conn, settings.storage_limit_mb)
    if result.skipped_rewrite_reason:
        print(f"left gaps inside the tables: {result.skipped_rewrite_reason}")


def cmd_storage(args: argparse.Namespace) -> None:
    settings = get_settings()
    with connect(settings.require_database_url()) as conn:
        if args.shrink:
            before = storage_use(conn, settings.storage_limit_mb, settings.storage_stop_ratio)
            _shrink(conn, settings)
            print(f"before: {before.describe()}")
        elif args.vacuum:
            reclaim_space(conn)
        storage = storage_use(conn, settings.storage_limit_mb, settings.storage_stop_ratio)
    print(storage.describe())
    if not storage.measured_free_space:
        print("(pgstattuple isn't installed, so freed space can't be measured)")


def cmd_jobs(args: argparse.Namespace) -> None:
    with connect(get_settings().require_database_url()) as conn:
        jobs = list_jobs(conn, limit=args.limit)
    for job in jobs:
        print(
            f"{job['id']:>4}  {job['created_at']:%Y-%m-%d %H:%M}  {job['framework']:<14} "
            f"{job['kind']:<8} {job['status']:<10} {job['stage']:<10} {job['message']}"
        )


def cmd_reviews(args: argparse.Namespace) -> None:
    # Listing reads only the queue table, so it needs no model keys.
    with open_pool(get_settings().require_database_url(), max_size=1) as pool:
        records = PostgresReviewStore(pool).list(args.status, args.limit)
    if not records:
        print(f"no {args.status} reviews")
    for record in records:
        print(f"{record.thread_id}  {record.created_at:%Y-%m-%d %H:%M}  {record.question}")
        print(f"    reasons: {', '.join(record.reasons) or '-'}")


def cmd_review(args: argparse.Namespace) -> None:
    decision = ReviewDecision(
        action=args.action, answer=args.answer, note=args.note, reviewer=args.reviewer
    )

    def apply(agent: AgentService) -> None:
        try:
            _print_result(agent.decide(args.thread_id, decision))
        except (ReviewNotFound, ReviewAlreadyDecided, InvalidDecision) as error:
            raise RuntimeError(f"{type(error).__name__}: {error}") from error

    _with_agent(apply)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="citewise", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("migrate", help="apply database migrations").set_defaults(func=cmd_migrate)

    choices = [*FRAMEWORKS]
    docs = commands.add_parser("ingest-docs", help="load a built-in framework's documentation")
    docs.add_argument(
        "--framework",
        default=DEFAULT_FRAMEWORK,
        choices=[*BUILT_IN, "all"],
        help="which framework's docs to load (default: fastapi)",
    )
    docs.add_argument("--path", help="a local checkout of the docs repo (skips cloning)")
    docs.add_argument("--ref", help="branch or tag to clone (default: the framework's own)")
    docs.set_defaults(func=cmd_ingest_docs)

    commands.add_parser("frameworks", help="list the frameworks Citewise knows").set_defaults(
        func=cmd_frameworks
    )

    add = commands.add_parser(
        "add-docs", help="crawl a docs site from a link and add it (or refresh it if known)"
    )
    add.add_argument("url", help="a link to the docs, e.g. https://docs.astro.build/en/")
    add.add_argument("--name", help="the framework's name, e.g. Astro")
    add.add_argument("--language", help="the language its code examples use, e.g. TypeScript")
    add.add_argument("--description", help="one line on what it covers (for routing questions)")
    add.add_argument(
        "--prefix", help="only index pages under this path (default: the first folder)"
    )
    add.add_argument("--max-pages", type=int, help="most pages to index (default 300)")
    add.add_argument("--example", action="append", help="an example question (up to 3)")
    add.add_argument("--queue-only", action="store_true", help="queue the job without running it")
    add.set_defaults(func=cmd_add_docs)

    refresh = commands.add_parser(
        "refresh-docs", help="re-read a framework's docs and re-embed only what changed"
    )
    refresh.add_argument("framework", choices=choices)
    refresh.add_argument("--queue-only", action="store_true")
    refresh.set_defaults(func=cmd_refresh_docs)

    run_job_parser = commands.add_parser("run-job", help="run a queued index job (the workflow)")
    run_job_parser.add_argument("job_id", type=int)
    run_job_parser.add_argument(
        "--fail", metavar="MESSAGE", help="record the job as failed instead of running it"
    )
    run_job_parser.set_defaults(func=cmd_run_job)

    remove = commands.add_parser(
        "remove-docs", help="delete a framework's pages and passages and take it out of the picker"
    )
    remove.add_argument("framework", help="the framework's key, e.g. flask")
    remove.add_argument("--yes", action="store_true", help="don't ask to confirm")
    remove.set_defaults(func=cmd_remove_docs)

    storage = commands.add_parser("storage", help="show the database's storage use")
    storage.add_argument(
        "--vacuum", action="store_true", help="VACUUM first, so freed space is counted"
    )
    storage.add_argument(
        "--shrink",
        action="store_true",
        help="give freed space back so the database's size drops (rebuilds indexes)",
    )
    storage.set_defaults(func=cmd_storage)

    jobs = commands.add_parser("jobs", help="list recent index jobs")
    jobs.add_argument("--limit", type=int, default=10)
    jobs.set_defaults(func=cmd_jobs)

    issues = commands.add_parser("ingest-issues", help="load closed FastAPI issues")
    issues.add_argument("--max-issues", type=int, default=500)
    issues.add_argument("--since", help="only issues updated after this ISO date")
    issues.add_argument("--include-not-planned", action="store_true")
    issues.set_defaults(func=cmd_ingest_issues)

    embed = commands.add_parser("embed", help="embed chunks that have no embedding yet")
    embed.add_argument("--batch-size", type=int, default=64)
    embed.add_argument("--limit", type=int)
    embed.set_defaults(func=cmd_embed)

    search = commands.add_parser("search", help="run hybrid retrieval for a question")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=8)
    search.add_argument("--source", choices=["docs", "issue"])
    search.add_argument("--framework", default=DEFAULT_FRAMEWORK, choices=choices)
    search.set_defaults(func=cmd_search)

    commands.add_parser("stats", help="count documents and chunks").set_defaults(func=cmd_stats)

    ask = commands.add_parser("ask", help="ask the agent a question")
    ask.add_argument("question")
    ask.add_argument("--framework", default=DEFAULT_FRAMEWORK, choices=choices)
    ask.set_defaults(func=cmd_ask)

    examples = commands.add_parser(
        "examples", help="ask each framework's example questions and report the outcomes"
    )
    examples.add_argument("--framework", default="all", choices=[*choices, "all"])
    examples.add_argument("--limit", type=int, default=3, help="questions per framework")
    examples.set_defaults(func=cmd_examples)

    reviews = commands.add_parser("reviews", help="list the human review queue")
    reviews.add_argument(
        "--status", default="pending", choices=["pending", "approved", "edited", "rejected"]
    )
    reviews.add_argument("--limit", type=int, default=20)
    reviews.set_defaults(func=cmd_reviews)

    review = commands.add_parser("review", help="approve, edit or reject a paused answer")
    review.add_argument("thread_id")
    review.add_argument("action", choices=["approve", "edit", "reject"])
    review.add_argument("--answer", help="the corrected answer (required for edit)")
    review.add_argument("--note", help="why, for the audit trail")
    review.add_argument("--reviewer")
    review.set_defaults(func=cmd_review)
    return parser


def main(argv: list[str] | None = None) -> None:
    # Frameworks added from a link are valid --framework choices too.
    database_url = get_settings().database_url
    if database_url:
        install_registry_loader(database_url)
        FRAMEWORKS.refresh()
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.DEBUG if args.verbose else logging.WARNING)
    try:
        args.func(args)
    except (RuntimeError, ValueError, httpx.HTTPError, psycopg.OperationalError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
