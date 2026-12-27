"""The agent as the API and CLI see it: ask, look up, and decide reviews.

The graph stays pure (no queue writes inside nodes, because nodes before an
interrupt re-run on resume). This layer does the bookkeeping around it: one
LangGraph ``thread_id`` per question, a review-queue row when a run pauses, and
the claim/resume/complete sequence when a reviewer decides.
"""

import uuid
from dataclasses import dataclass, field
from typing import Literal

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from citewise.agent.reviews import ReviewRecord, ReviewStore
from citewise.agent.state import ReviewDecision, Status
from citewise.frameworks import DEFAULT_FRAMEWORK, get_framework

RunStatus = Status | Literal["pending_review"]

_DECISION_STATUS = {"approve": "approved", "edit": "edited", "reject": "rejected"}


class InvalidDecision(ValueError):
    """The decision can't apply to this run (for example, approving an empty draft)."""


@dataclass
class RunResult:
    thread_id: str
    status: RunStatus
    answer: str | None
    citations: list[dict] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    usage: list[dict] = field(default_factory=list)
    # The self-check's confidence (0 to 1), or None when it didn't run.
    confidence: float | None = None
    framework: str = DEFAULT_FRAMEWORK
    question: str = ""
    # For a declined question: another framework whose docs could answer it.
    suggested_framework: str | None = None


class AgentService:
    def __init__(self, graph: CompiledStateGraph, reviews: ReviewStore) -> None:
        self.graph = graph
        self.reviews = reviews

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def ask(self, question: str, framework: str = DEFAULT_FRAMEWORK) -> RunResult:
        """Run a new question through the graph until it finishes or pauses for review.

        Raises ``ValueError`` for a framework Citewise doesn't know.
        """
        framework = get_framework(framework).key
        thread_id = uuid.uuid4().hex
        self.graph.invoke({"question": question, "framework": framework}, self._config(thread_id))
        result = self.get(thread_id)
        assert result is not None  # the run we just made always has state
        if result.status == "pending_review":
            [pending] = self.graph.get_state(self._config(thread_id)).interrupts
            self.reviews.add(thread_id, pending.value)
        return result

    def get(self, thread_id: str) -> RunResult | None:
        """The current outcome of a run, read from its latest checkpoint."""
        snapshot = self.graph.get_state(self._config(thread_id))
        values = snapshot.values
        if not values:
            return None
        confidence = values.get("check", {}).get("confidence")
        framework = values.get("framework") or DEFAULT_FRAMEWORK
        extra = {
            "question": values.get("question", ""),
            "suggested_framework": values.get("suggested_framework"),
        }
        if snapshot.interrupts:
            return RunResult(
                thread_id=thread_id,
                status="pending_review",
                answer=None,
                citations=values.get("citations", []),
                review_reasons=values.get("review_reasons", []),
                usage=values.get("usage", []),
                confidence=confidence,
                framework=framework,
                **extra,
            )
        return RunResult(
            thread_id=thread_id,
            status=values["status"],
            answer=values["answer"],
            citations=values.get("citations", []),
            review_reasons=values.get("review_reasons", []),
            usage=values.get("usage", []),
            confidence=confidence,
            framework=framework,
            **extra,
        )

    def decide(self, thread_id: str, decision: ReviewDecision) -> RunResult:
        """Apply a reviewer's decision and resume the paused run to its final answer.

        Raises ``ReviewNotFound``, ``ReviewAlreadyDecided`` or ``InvalidDecision``.
        """
        record: ReviewRecord = self.reviews.claim(thread_id)
        try:
            if decision.action == "approve" and not record.request.get("draft", "").strip():
                raise InvalidDecision(
                    "there is no draft to approve; edit in an answer or reject instead"
                )
            self.graph.invoke(Command(resume=decision.model_dump()), self._config(thread_id))
        except BaseException:
            self.reviews.release(thread_id)
            raise
        self.reviews.complete(thread_id, _DECISION_STATUS[decision.action], decision.model_dump())
        result = self.get(thread_id)
        assert result is not None
        return result
