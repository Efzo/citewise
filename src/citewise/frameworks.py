"""The frameworks Citewise can answer about, and where each one's documentation lives.

There are two kinds:

* Built-in frameworks, listed in this file. Their docs are read from the git
  repository that holds the docs source, with a reader in
  ``citewise/ingest/sources.py`` for each layout.
* Frameworks added from a link on the admin page (or ``citewise add-docs``).
  Their docs are crawled from the published site (``citewise/ingest/web.py``)
  and their settings live in the ``docs_sources`` table, so adding one needs no
  code change or deploy. ``citewise.docsources`` loads them into the registry.

Everything downstream (ingestion, retrieval, the agent's prompts, the API and
the page's picker) works from ``FRAMEWORKS``, which holds both kinds.
"""

import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit


@dataclass(frozen=True)
class DocsSource:
    """A git repository that holds a framework's documentation source."""

    repo: str  # owner/name on GitHub
    ref: str  # branch or tag to read
    reader: str  # which reader in citewise.ingest.sources turns the files into pages
    paths: tuple[str, ...]  # sparse-checkout paths the reader needs
    base_url: str  # where the published docs live

    @property
    def describe(self) -> str:
        return f"{self.repo}@{self.ref}"


@dataclass(frozen=True)
class WebDocsSource:
    """A published documentation site, crawled page by page."""

    start_url: str  # the link pasted on the admin page
    path_prefix: str  # only pages whose path starts with this are indexed
    max_pages: int

    @property
    def origin(self) -> str:
        parts = urlsplit(self.start_url)
        return f"{parts.scheme}://{parts.netloc}"

    @property
    def base_url(self) -> str:
        return f"{self.origin}{self.path_prefix}"

    @property
    def describe(self) -> str:
        return self.base_url


@dataclass(frozen=True)
class Framework:
    key: str
    name: str
    language: str
    # One line the classifier uses to decide what's in scope.
    scope: str
    docs: DocsSource | WebDocsSource
    examples: tuple[str, ...] = field(default=())
    # Closed GitHub issues are loaded too when this is set (`citewise ingest-issues`).
    issues_repo: str | None = None
    # Other names people use for it in a question, matched as whole words.
    aliases: tuple[str, ...] = field(default=())
    # Words people still use for a feature the docs now call something else, as
    # (word in the question, word the docs use). Added to the search query.
    query_terms: tuple[tuple[str, str], ...] = field(default=())

    @property
    def sources_label(self) -> str:
        return "official docs and closed GitHub issues" if self.issues_repo else "official docs"

    @property
    def added_from_link(self) -> bool:
        return isinstance(self.docs, WebDocsSource)


BUILT_IN: dict[str, Framework] = {
    framework.key: framework
    for framework in (
        Framework(
            key="fastapi",
            name="FastAPI",
            language="Python",
            scope="the FastAPI web framework, including Starlette, Pydantic, Uvicorn and "
            "deployment in a FastAPI context",
            docs=DocsSource(
                repo="fastapi/fastapi",
                ref="master",
                reader="fastapi",
                paths=("docs/en", "docs_src"),
                base_url="https://fastapi.tiangolo.com/",
            ),
            examples=(
                "How do I run code after the response is sent?",
                "How do I share a database session with Depends?",
                "How do I keep a password out of the response with a response model?",
            ),
            issues_repo="fastapi/fastapi",
            aliases=("fast api",),
        ),
        Framework(
            key="nestjs",
            name="NestJS",
            language="TypeScript",
            scope="the NestJS Node.js framework and its official packages (GraphQL, "
            "microservices, WebSockets, CLI, testing)",
            docs=DocsSource(
                repo="nestjs/docs.nestjs.com",
                ref="master",
                reader="nestjs",
                paths=("content", "src/app"),
                base_url="https://docs.nestjs.com/",
            ),
            examples=(
                "How do I protect a route with a guard?",
                "How do I validate a request body with pipes?",
                "How do I read environment variables with ConfigModule?",
            ),
            aliases=("nest.js", "nest js"),
        ),
        Framework(
            key="nextjs",
            name="Next.js",
            language="TypeScript",
            scope="the Next.js React framework (App Router, Pages Router, data fetching, "
            "caching, routing, rendering, deployment and configuration)",
            docs=DocsSource(
                repo="vercel/next.js",
                ref="canary",
                reader="nextjs",
                paths=("docs",),
                base_url="https://nextjs.org/docs/",
            ),
            examples=(
                "When should I use a Client Component?",
                "How do I revalidate cached data after a mutation?",
                "How do I redirect signed-out users with Proxy?",
            ),
            aliases=("next.js", "next js", "app router", "pages router"),
            # Next.js 16 renamed Middleware to Proxy; the middleware page is now a stub.
            query_terms=(("middleware", "proxy"),),
        ),
        Framework(
            key="typescript",
            name="TypeScript",
            language="TypeScript",
            scope="the TypeScript language, its type system, compiler options and tsconfig",
            docs=DocsSource(
                repo="microsoft/TypeScript-Website",
                ref="v2",
                reader="typescript",
                paths=("packages/documentation/copy/en",),
                base_url="https://www.typescriptlang.org/",
            ),
            examples=(
                "What's the difference between an interface and a type alias?",
                "How do I narrow a union type?",
                "What does the satisfies operator do?",
            ),
            aliases=("tsconfig",),
        ),
        Framework(
            key="spring-boot",
            name="Spring Boot",
            language="Java",
            scope="the Spring Boot Java framework, its auto-configuration, starters, "
            "configuration properties, Actuator and build plugins",
            docs=DocsSource(
                repo="spring-projects/spring-boot",
                ref="main",
                reader="spring-boot",
                paths=(
                    "documentation/spring-boot-docs/src/docs/antora",
                    "documentation/spring-boot-docs/src/main/java",
                ),
                base_url="https://docs.spring.io/spring-boot/",
            ),
            examples=(
                "How do I externalize configuration with application.yaml?",
                "How do I add a custom health indicator?",
                "How do I connect to a database with Spring Data JPA?",
            ),
            aliases=("spring", "springboot"),
        ),
        Framework(
            key="django",
            name="Django",
            language="Python",
            scope="the Django Python web framework (models, the ORM, views, templates, "
            "forms, admin, authentication, settings and deployment)",
            docs=DocsSource(
                repo="django/django",
                ref="stable/6.1.x",
                reader="django",
                paths=("docs",),
                base_url="https://docs.djangoproject.com/en/6.1/",
            ),
            examples=(
                "How do I add a custom manager to a model?",
                "How do I write a class-based view for a form?",
                "How do I run a data migration?",
            ),
            aliases=("drf",),
        ),
        Framework(
            key="flask",
            name="Flask",
            language="Python",
            scope="the Flask Python web framework and its core concepts (routing, "
            "blueprints, application and request contexts, templating, configuration)",
            docs=DocsSource(
                repo="pallets/flask",
                ref="stable",
                reader="flask",
                paths=("docs",),
                base_url="https://flask.palletsprojects.com/en/stable/",
            ),
            examples=(
                "How do I organize an app with blueprints?",
                "What is the application context?",
                "How do I load configuration from environment variables?",
            ),
            aliases=("werkzeug",),
        ),
    )
}

DEFAULT_FRAMEWORK = "fastapi"


class FrameworkRegistry(Mapping[str, Framework]):
    """The built-in frameworks plus the ones added from a link.

    Added frameworks are swapped in as a whole new dict, never edited in place,
    so a request iterating the registry while another refreshes it never sees a
    half-updated one.
    """

    def __init__(self, built_in: dict[str, Framework]) -> None:
        self._built_in = dict(built_in)
        self._all = dict(built_in)
        self._loader: Callable[[], Iterable[Framework]] | None = None
        self._loaded_at: float | None = None  # None: never loaded
        self._lock = threading.Lock()

    def __getitem__(self, key: str) -> Framework:
        return self._all[key]

    def __iter__(self) -> Iterator[str]:
        return iter(list(self._all))

    def __len__(self) -> int:
        return len(self._all)

    def values(self) -> list[Framework]:  # type: ignore[override]
        return list(self._all.values())

    def items(self) -> list[tuple[str, Framework]]:  # type: ignore[override]
        return list(self._all.items())

    def set_added(self, frameworks: Iterable[Framework], removed: Iterable[str] = ()) -> None:
        """Replace the added frameworks, and hide the built-in ones in ``removed``."""
        hidden = set(removed)
        merged = {key: f for key, f in self._built_in.items() if key not in hidden}
        for framework in frameworks:
            if framework.key not in self._built_in:
                merged[framework.key] = framework
        self._all = merged

    def set_loader(
        self, loader: Callable[[], tuple[Iterable[Framework], Iterable[str]]] | None
    ) -> None:
        """Where added and removed frameworks come from (the database); None turns it off.

        The loader returns (frameworks added from a link, keys of removed built-ins).
        """
        self._loader = loader
        self._loaded_at: float | None = None  # None: never loaded
        if loader is None:
            self._all = dict(self._built_in)

    def _fresh(self, max_age_seconds: float) -> bool:
        # A process that has never loaded always loads. Comparing with 0.0 instead
        # skipped the first load on a server whose clock started under a minute ago,
        # which is every fresh serverless instance.
        loaded_at = self._loaded_at
        return (
            bool(max_age_seconds)
            and loaded_at is not None
            and time.monotonic() - loaded_at < max_age_seconds
        )

    def refresh(self, max_age_seconds: float = 0.0) -> bool:
        """Reload added frameworks if the last load is older than ``max_age_seconds``.

        Returns False when there is no loader or loading failed; the registry then
        keeps what it had, so a database blip never hides the built-in frameworks.
        """
        loader = self._loader
        if loader is None:
            return False
        if self._fresh(max_age_seconds):
            return True
        with self._lock:
            if self._fresh(max_age_seconds):
                return True
            try:
                frameworks, removed = loader()
                frameworks, removed = list(frameworks), list(removed)
            except Exception:  # the loader logs its own errors
                self._loaded_at = time.monotonic()  # don't retry on every request
                return False
            self.set_added(frameworks, removed)
            self._loaded_at = time.monotonic()
        return True


FRAMEWORKS = FrameworkRegistry(BUILT_IN)


def mentioned_framework(text: str, exclude: str | None = None) -> str | None:
    """The key of the first known framework a question names, if any (other than ``exclude``)."""
    lowered = text.lower()
    best: tuple[int, str] | None = None
    for framework in FRAMEWORKS.values():
        if framework.key == exclude:
            continue
        for name in (framework.name, framework.key, *framework.aliases):
            match = re.search(rf"(?<![\w.]){re.escape(name.lower())}(?![\w])", lowered)
            if match and (best is None or match.start() < best[0]):
                best = (match.start(), framework.key)
    return best[1] if best else None


def expand_query(query: str, framework: Framework) -> str:
    """Add the docs' own word for any renamed feature the query names."""
    lowered = query.lower()
    extra = [
        docs_word
        for word, docs_word in framework.query_terms
        if re.search(rf"\b{re.escape(word)}\b", lowered)
        and not re.search(rf"\b{re.escape(docs_word)}\b", lowered)
    ]
    return " ".join([query, *extra]) if extra else query


def get_framework(key: str) -> Framework:
    """Look a framework up by key. A key that isn't known yet triggers one reload
    (at most every few seconds), so a framework added a moment ago is found."""
    framework = FRAMEWORKS.get(key)
    if framework is None and FRAMEWORKS.refresh(max_age_seconds=5):
        framework = FRAMEWORKS.get(key)
    if framework is None:
        known = ", ".join(FRAMEWORKS)
        raise ValueError(f"unknown framework {key!r}; choose one of: {known}")
    return framework


def framework_key(name: str) -> str:
    """The key a framework added by name gets: "Astro Starlight" -> "astro-starlight"."""
    key = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return key[:40].strip("-")
