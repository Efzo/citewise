"""The frameworks Citewise can answer about, and where each one's documentation lives.

Adding a framework means adding an entry here and, if its docs use a layout no
existing reader handles, a reader in ``citewise/ingest/sources.py``. Everything
downstream (ingestion, retrieval, the agent's prompts, the API and the page's
picker) works from this registry.
"""

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class DocsSource:
    """A git repository that holds a framework's documentation source."""

    repo: str  # owner/name on GitHub
    ref: str  # branch or tag to read
    reader: str  # which reader in citewise.ingest.sources turns the files into pages
    paths: tuple[str, ...]  # sparse-checkout paths the reader needs
    base_url: str  # where the published docs live


@dataclass(frozen=True)
class Framework:
    key: str
    name: str
    language: str
    # One line the classifier uses to decide what's in scope.
    scope: str
    docs: DocsSource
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


FRAMEWORKS: dict[str, Framework] = {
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
    try:
        return FRAMEWORKS[key]
    except KeyError:
        known = ", ".join(FRAMEWORKS)
        raise ValueError(f"unknown framework {key!r}; choose one of: {known}") from None
