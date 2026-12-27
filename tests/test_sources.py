"""Framework registry and the docs readers, on small checkouts built in a temp folder."""

from pathlib import Path

import pytest

from citewise.frameworks import FRAMEWORKS, get_framework, mentioned_framework
from citewise.ingest.sources import READERS, iter_pages, nest_routes, spring_include_code

FILLER = "This paragraph is long enough to count as a real page of documentation. " * 4


def write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_every_framework_has_a_reader_and_examples():
    for framework in FRAMEWORKS.values():
        assert framework.docs.reader in READERS, framework.key
        assert framework.examples, framework.key
        assert framework.docs.base_url.startswith("https://"), framework.key


def test_unknown_framework_is_an_error():
    with pytest.raises(ValueError, match="unknown framework"):
        get_framework("cobol-on-cogs")


def test_nest_routes_follow_the_angular_router(tmp_path):
    write(tmp_path, "content/middlewares.md", f"### Middleware\n\n{FILLER}")
    write(
        tmp_path,
        "content/fundamentals/dependency-injection.md",
        f"### Custom providers\n\n{FILLER}",
    )
    pages = tmp_path / "src/app/homepage/pages"
    write(
        tmp_path,
        "src/app/homepage/pages/middlewares/middlewares.component.ts",
        "export class MiddlewaresComponent {}\n templateUrl: './middlewares.component.html',",
    )
    write(
        tmp_path,
        "src/app/homepage/pages/fundamentals/dependency-injection/dependency-injection.component.ts",
        "export class DependencyInjectionComponent {}\n"
        "templateUrl: './dependency-injection.component.html',",
    )
    write(
        tmp_path,
        "src/app/app.routes.ts",
        "{ path: 'middleware', component: MiddlewaresComponent },\n"
        "{ path: 'fundamentals', loadChildren: () =>\n"
        "  import('./homepage/pages/fundamentals/fundamentals.routes').then((r) => r.X) },",
    )
    write(
        tmp_path,
        "src/app/homepage/pages/fundamentals/fundamentals.routes.ts",
        "{ path: 'custom-providers', component: DependencyInjectionComponent },",
    )
    assert pages.is_dir()

    assert nest_routes(tmp_path) == {
        "middlewares.md": "middleware",
        "fundamentals/dependency-injection.md": "fundamentals/custom-providers",
    }
    urls = {page.rel_path: page.url for page in iter_pages(tmp_path, get_framework("nestjs"))}
    assert urls["middlewares.md"] == "https://docs.nestjs.com/middleware"


def test_nextjs_skips_pages_that_reuse_other_content(tmp_path):
    write(
        tmp_path,
        "docs/01-app/01-intro.mdx",
        f"---\ntitle: Intro\n---\n\n<AppOnly>\n\n{FILLER}\n\n</AppOnly>\n",
    )
    write(tmp_path, "docs/02-pages/01-intro.mdx", "---\ntitle: Intro\nsource: app/intro\n---\n")

    [page] = iter_pages(tmp_path, get_framework("nextjs"))
    assert page.url == "https://nextjs.org/docs/app/intro"
    assert page.markdown.startswith("# Intro\n")
    assert "AppOnly" not in page.markdown


def test_typescript_needs_a_permalink(tmp_path):
    copy = "packages/documentation/copy/en"
    write(
        tmp_path,
        f"{copy}/handbook-v2/Basics.md",
        f"---\ntitle: The Basics\npermalink: /docs/handbook/2/basic-types.html\n---\n{FILLER}",
    )
    write(
        tmp_path,
        f"{copy}/handbook-v1/Old.md",
        f"---\ntitle: Old\npermalink: /docs/old.html\n---\n{FILLER}",
    )
    write(tmp_path, f"{copy}/misc/NoLink.md", f"---\ntitle: No link\n---\n{FILLER}")

    [page] = iter_pages(tmp_path, get_framework("typescript"))
    assert page.url == "https://www.typescriptlang.org/docs/handbook/2/basic-types.html"


def test_spring_include_code_picks_the_example_from_the_section_package(tmp_path):
    java = "documentation/spring-boot-docs/src/main/java/org/springframework/boot/docs"
    write(tmp_path, f"{java}/web/servlet/springmvc/MyController.java", "/* licence */\nclass A {}")
    write(tmp_path, f"{java}/web/reactive/webflux/MyController.java", "class B {}")
    resolve = spring_include_code(tmp_path)

    assert resolve("MyController", "web.servlet.spring-mvc") == ("java", "class A {}")
    assert resolve("MyController", "web.reactive.webflux") == ("java", "class B {}")
    assert resolve("Missing", "web") is None


def test_flask_and_django_pages(tmp_path):
    write(tmp_path, "docs/blueprints.rst", f"Blueprints\n==========\n\n{FILLER}\n")
    write(tmp_path, "docs/changes.rst", f"Changes\n=======\n\n{FILLER}\n")
    [page] = iter_pages(tmp_path, get_framework("flask"))
    assert page.title == "Blueprints"
    assert page.url == "https://flask.palletsprojects.com/en/stable/blueprints/"


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("how to start a new Django project?", "django"),
        ("Next.js app router caching", "nextjs"),
        ("Spring Boot actuator health", "spring-boot"),
        ("Is NestJS or Django better?", "nestjs"),  # the first one named
        ("How do I nest blueprints?", None),
        ("What's the weather?", None),
    ],
)
def test_mentioned_framework(question, expected):
    assert mentioned_framework(question) == expected


def test_mentioned_framework_skips_the_current_one():
    assert mentioned_framework("FastAPI vs Flask", exclude="fastapi") == "flask"
