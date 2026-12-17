"""Fetch closed FastAPI issues and their comments from the GitHub REST API.

Issue text is written by the public, so it is treated strictly as data: it is
stored and cited, never followed. The week 3 eval set seeds issues with
prompt-injection text to prove the agent holds that line.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime

import httpx

from citewise.ingest.chunking import Section

GITHUB_API = "https://api.github.com"
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
# GitHub issue forms render unfilled optional fields as this placeholder.
_NO_RESPONSE_RE = re.compile(r"^_No response_\s*$", re.MULTILINE)


class GitHubRateLimitError(RuntimeError):
    pass


@dataclass
class IssueComment:
    id: int
    author: str
    body: str
    created_at: datetime
    url: str


@dataclass
class Issue:
    number: int
    title: str
    body: str
    url: str
    author: str | None
    state_reason: str | None
    labels: list[str]
    created_at: datetime
    closed_at: datetime | None
    comments_count: int
    comments: list[IssueComment] = field(default_factory=list)


def clean_body(text: str | None) -> str:
    text = _HTML_COMMENT_RE.sub("", text or "")
    text = _NO_RESPONSE_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _parse_time(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value.replace("Z", "+00:00")) if value else None


def parse_issue(raw: dict) -> Issue:
    return Issue(
        number=raw["number"],
        title=raw["title"].strip(),
        body=clean_body(raw.get("body")),
        url=raw["html_url"],
        author=(raw.get("user") or {}).get("login"),
        state_reason=raw.get("state_reason"),
        labels=[label["name"] for label in raw.get("labels", [])],
        created_at=_parse_time(raw["created_at"]),
        closed_at=_parse_time(raw.get("closed_at")),
        comments_count=raw.get("comments", 0),
    )


def parse_comments(raw_comments: list[dict]) -> list[IssueComment]:
    """Keep human comments with text; drop bots such as CI and stale-issue workflows."""
    comments = []
    for raw in raw_comments:
        user = raw.get("user") or {}
        body = clean_body(raw.get("body"))
        if not body or user.get("type") == "Bot":
            continue
        comments.append(
            IssueComment(
                id=raw["id"],
                author=user.get("login", "ghost"),
                body=body,
                created_at=_parse_time(raw["created_at"]),
                url=raw["html_url"],
            )
        )
    return comments


def issue_sections(issue: Issue) -> list[Section]:
    """Lay out an issue as sections: the question first, then each comment.

    Every section carries the issue title in its heading path, so keyword search
    matches the title (the most specific text in an issue) for every chunk.
    """
    title = f"#{issue.number}: {issue.title}"
    sections = [
        Section(
            heading_path=[title, f"Question by @{issue.author or 'ghost'}"],
            anchor=None,
            body=issue.body or issue.title,
        )
    ]
    for comment in issue.comments:
        sections.append(
            Section(
                heading_path=[title, f"Comment by @{comment.author}"],
                anchor=f"issuecomment-{comment.id}",
                body=comment.body,
            )
        )
    return sections


class GitHubClient:
    """Minimal REST client: paginated closed issues and per-issue comments."""

    def __init__(
        self,
        repo: str,
        token: str | None = None,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self.repo = repo
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "citewise-ingest",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._http = client or httpx.Client(base_url=GITHUB_API, timeout=30.0)
        self._http.headers.update(headers)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "GitHubClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _get(self, path: str, params: dict) -> httpx.Response:
        response = self._http.get(path, params=params)
        if (
            response.status_code in (403, 429)
            and response.headers.get("x-ratelimit-remaining") == "0"
        ):
            raise GitHubRateLimitError(
                "GitHub API rate limit reached. Set GITHUB_TOKEN to raise the limit, "
                f"or wait until {response.headers.get('x-ratelimit-reset')} (epoch seconds)."
            )
        response.raise_for_status()
        return response

    def closed_issues(self, *, since: datetime | None = None) -> Iterator[Issue]:
        """Yield closed issues (not pull requests), most recently updated first."""
        params: dict = {
            "state": "closed",
            "sort": "updated",
            "direction": "desc",
            "per_page": 100,
            "page": 1,
        }
        if since:
            params["since"] = since.isoformat()
        while True:
            page = self._get(f"/repos/{self.repo}/issues", params).json()
            if not page:
                return
            for raw in page:
                if "pull_request" in raw:  # the issues endpoint also returns PRs
                    continue
                yield parse_issue(raw)
            params["page"] += 1

    def comments(self, number: int) -> list[IssueComment]:
        raw: list[dict] = []
        params = {"per_page": 100, "page": 1}
        while True:
            page = self._get(f"/repos/{self.repo}/issues/{number}/comments", params).json()
            raw.extend(page)
            if len(page) < params["per_page"]:
                return parse_comments(raw)
            params["page"] += 1
