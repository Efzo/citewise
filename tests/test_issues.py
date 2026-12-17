import httpx
import pytest

from citewise.ingest.chunking import chunk_sections
from citewise.ingest.issues import (
    GitHubClient,
    GitHubRateLimitError,
    clean_body,
    issue_sections,
    parse_comments,
    parse_issue,
)


def raw_issue(number: int, **extra) -> dict:
    return {
        "number": number,
        "title": f"Issue {number}",
        "body": "Body",
        "html_url": f"https://github.com/fastapi/fastapi/issues/{number}",
        "user": {"login": "alice", "type": "User"},
        "state_reason": "completed",
        "labels": [{"name": "question"}],
        "created_at": "2025-01-02T03:04:05Z",
        "closed_at": "2025-01-03T03:04:05Z",
        "comments": 0,
        **extra,
    }


def raw_comment(comment_id: int, body: str, user_type: str = "User") -> dict:
    return {
        "id": comment_id,
        "body": body,
        "user": {"login": "bob", "type": user_type},
        "created_at": "2025-01-02T05:00:00Z",
        "html_url": f"https://github.com/fastapi/fastapi/issues/1#issuecomment-{comment_id}",
    }


def test_clean_body_strips_template_noise():
    body = "<!-- please fill in -->\n### Example\n\n_No response_\n\n\n\nReal text"
    assert clean_body(body) == "### Example\n\nReal text"
    assert clean_body(None) == ""


def test_parse_issue_reads_fields():
    issue = parse_issue(raw_issue(42))
    assert issue.number == 42
    assert issue.labels == ["question"]
    assert issue.closed_at.year == 2025
    assert issue.author == "alice"


def test_parse_comments_drops_bots_and_empty_bodies():
    comments = parse_comments(
        [raw_comment(1, "Use Depends."), raw_comment(2, "stale", "Bot"), raw_comment(3, "  ")]
    )
    assert [c.id for c in comments] == [1]


def test_issue_sections_cite_each_comment():
    issue = parse_issue(raw_issue(7, title="422 on POST with Form"))
    issue.comments = parse_comments([raw_comment(99, "Install python-multipart.")])
    chunks = chunk_sections(issue_sections(issue))
    assert [c.heading for c in chunks] == [
        "#7: 422 on POST with Form > Question by @alice",
        "#7: 422 on POST with Form > Comment by @bob",
    ]
    assert chunks[0].anchor is None
    assert chunks[1].anchor == "issuecomment-99"


def _client(handler) -> GitHubClient:
    http = httpx.Client(base_url="https://api.github.com", transport=httpx.MockTransport(handler))
    return GitHubClient("fastapi/fastapi", "token", client=http)


def test_closed_issues_paginates_and_skips_pull_requests():
    pages = {
        "1": [raw_issue(1), raw_issue(2, pull_request={"url": "x"})],
        "2": [raw_issue(3)],
        "3": [],
    }
    seen_auth = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        assert request.url.params["state"] == "closed"
        return httpx.Response(200, json=pages[request.url.params["page"]])

    with _client(handler) as client:
        numbers = [issue.number for issue in client.closed_issues()]
    assert numbers == [1, 3]
    assert seen_auth[0] == "Bearer token"


def test_comments_follow_pages_until_a_short_page():
    def handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params["page"])
        count = 100 if page == 1 else 3
        start = (page - 1) * 100
        return httpx.Response(
            200, json=[raw_comment(start + i, f"c{start + i}") for i in range(count)]
        )

    with _client(handler) as client:
        assert len(client.comments(1)) == 103


def test_rate_limit_raises_a_clear_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403, headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1700000000"}
        )

    with _client(handler) as client, pytest.raises(GitHubRateLimitError, match="GITHUB_TOKEN"):
        list(client.closed_issues())
