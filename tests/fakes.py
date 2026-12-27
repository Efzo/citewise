"""Test doubles for the agent: scripted models, fixed retrieval, an in-memory queue."""

import json
from datetime import UTC, datetime

from langgraph.checkpoint.memory import InMemorySaver

from citewise.agent import AgentService, ReviewAlreadyDecided, ReviewNotFound, ReviewRecord
from citewise.agent.graph import AgentConfig, build_graph
from citewise.agent.state import Passage
from citewise.models import Completion, ModelRouter, ModelSpec


class FakeChatModel:
    """Returns scripted replies in order and records every prompt it was sent.

    A reply can be a dict (sent as JSON) or a raw string (to test bad output).
    """

    def __init__(self, *replies: dict | str, name: str = "fake") -> None:
        self.spec = ModelSpec("anthropic", name)
        self.replies = list(replies)
        self.calls: list[dict] = []

    def complete(self, *, system: str, prompt: str, max_tokens: int) -> Completion:
        self.calls.append({"system": system, "prompt": prompt, "max_tokens": max_tokens})
        if not self.replies:
            raise AssertionError(f"{self.spec} was called more times than scripted")
        reply = self.replies.pop(0)
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return Completion(text=text, model=str(self.spec), input_tokens=100, output_tokens=20)


class FakeRetriever:
    def __init__(self, passages: list[Passage]) -> None:
        self.passages = passages
        self.queries: list[str] = []
        self.frameworks: list[str] = []
        self.questions: list[str | None] = []

    def retrieve(
        self, query: str, framework: str = "fastapi", question: str | None = None
    ) -> list[Passage]:
        self.queries.append(query)
        self.questions.append(question)
        self.frameworks.append(framework)
        return self.passages


class InMemoryReviewStore:
    """Same contract as PostgresReviewStore, without the database."""

    def __init__(self) -> None:
        self.records: dict[str, ReviewRecord] = {}

    def add(self, thread_id: str, request: dict) -> None:
        self.records.setdefault(
            thread_id,
            ReviewRecord(
                thread_id=thread_id,
                question=request["question"],
                reasons=list(request.get("reasons", [])),
                request=request,
                status="pending",
                decision=None,
                created_at=datetime.now(UTC),
                decided_at=None,
            ),
        )

    def list(self, status: str = "pending", limit: int = 50) -> list[ReviewRecord]:
        return [r for r in self.records.values() if r.status == status][:limit]

    def get(self, thread_id: str) -> ReviewRecord | None:
        return self.records.get(thread_id)

    def claim(self, thread_id: str) -> ReviewRecord:
        record = self.records.get(thread_id)
        if record is None:
            raise ReviewNotFound(thread_id)
        if record.status != "pending":
            raise ReviewAlreadyDecided(thread_id)
        record.status = "resolving"
        return record

    def release(self, thread_id: str) -> None:
        record = self.records[thread_id]
        if record.status == "resolving":
            record.status = "pending"

    def complete(self, thread_id: str, status: str, decision: dict) -> None:
        record = self.records[thread_id]
        record.status = status
        record.decision = decision
        record.decided_at = datetime.now(UTC)


def passage(number: int, content: str, source: str = "docs") -> Passage:
    return Passage(
        number=number,
        chunk_id=100 + number,
        source=source,
        title=f"Page {number}",
        heading=f"Page {number} > Section",
        url=f"https://fastapi.tiangolo.com/page-{number}/#section",
        content=content,
    )


PASSAGES = [
    passage(1, "Declare a parameter of type BackgroundTasks and call add_task()."),
    passage(2, "Tasks added with add_task run after the response has been sent."),
]

IN_SCOPE = {"category": "in_scope", "search_query": "BackgroundTasks run after response"}
OFF_TOPIC = {"category": "off_topic", "search_query": "weather"}
GOOD_DRAFT = {
    "answerable": True,
    "answer": "Add a `BackgroundTasks` parameter and call `add_task()` [1]. "
    "The task runs after the response is sent [2].",
}
CONFIDENT = {"supported": True, "confidence": 0.92, "unsupported_claims": [], "reason": "ok"}
UNSURE = {"supported": True, "confidence": 0.3, "unsupported_claims": [], "reason": "thin"}


def make_agent(
    *,
    fast: list[dict | str],
    answer: list[dict | str] | None = None,
    passages: list[Passage] | None = None,
    checkpointer=None,
    reviews: InMemoryReviewStore | None = None,
) -> tuple[AgentService, FakeChatModel, FakeChatModel, FakeRetriever]:
    """An AgentService over fakes. ``fast`` scripts classify then self-check replies."""
    fast_model = FakeChatModel(*fast, name="fast")
    answer_model = FakeChatModel(*(answer or []), name="answer")
    retriever = FakeRetriever(PASSAGES if passages is None else passages)
    graph = build_graph(
        ModelRouter({"answer": answer_model, "fast": fast_model}),
        retriever,
        checkpointer or InMemorySaver(),
        AgentConfig(review_confidence_threshold=0.7),
    )
    return (
        AgentService(graph, reviews or InMemoryReviewStore()),
        fast_model,
        answer_model,
        retriever,
    )
