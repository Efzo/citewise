"""The graph's state and the structured outputs each model step must return.

State is a ``TypedDict`` because that is what LangGraph checkpoints: every key
here is saved to Postgres after each node, so a run paused for review can be
resumed by a different process. Keep values JSON-friendly (dicts, lists,
strings), never live objects such as connections.
"""

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field, model_validator

Category = Literal["in_scope", "off_topic"]

# Final outcomes of a run. "pending_review" is not stored in the graph state;
# the service reports it while the graph is paused at the review interrupt.
Status = Literal["answered", "approved", "edited", "rejected", "declined"]

ReviewReason = Literal[
    "no_passages",  # retrieval found nothing to ground an answer
    "model_unanswerable",  # the drafter said the passages don't answer the question
    "missing_citations",  # the draft cites nothing
    "invalid_citations",  # the draft cites a passage number that doesn't exist
    "unsupported_claims",  # the self-check found claims no passage supports
    "low_confidence",  # the self-check's confidence is under the threshold
    "check_failed",  # the self-check's reply was unusable, so nobody vouched for the draft
]


class Passage(TypedDict):
    """A retrieved chunk as the drafter sees it, numbered for citation."""

    number: int  # 1-based; the drafter cites it as [number]
    chunk_id: int
    source: str  # "docs" or "issue"
    title: str
    heading: str
    url: str  # citation link, including the section or comment anchor
    content: str


class Citation(TypedDict):
    number: int
    source: str
    title: str
    heading: str
    url: str


class AgentState(TypedDict, total=False):
    # input
    question: str
    framework: str  # a key of citewise.frameworks.FRAMEWORKS
    # classify
    category: Category
    search_query: str
    # retrieve
    passages: list[Passage]
    # draft
    draft: str
    citations: list[Citation]
    answerable: bool
    # self-check
    check: dict
    review_reasons: list[ReviewReason]
    # human review
    review: dict
    # finalize
    status: Status
    answer: str
    # Token usage per model call. The reducer appends instead of overwriting,
    # so every node's spend survives into the final state.
    usage: Annotated[list[dict], operator.add]


# Structured outputs the model steps must return (validated by the router).


class Classification(BaseModel):
    category: Category
    search_query: str = Field(
        description="The question rewritten as a short keyword-rich search query."
    )


class Draft(BaseModel):
    answerable: bool = Field(description="False when the passages don't answer the question.")
    answer: str = Field(description="Markdown answer citing passages as [1], [2].")


class SelfCheck(BaseModel):
    supported: bool = Field(description="Every factual claim is backed by a cited passage.")
    confidence: float = Field(ge=0, le=1)
    unsupported_claims: list[str] = Field(default_factory=list)
    reason: str = ""


class ReviewDecision(BaseModel):
    """What a reviewer sends to resume a paused run."""

    action: Literal["approve", "edit", "reject"]
    answer: str | None = Field(
        default=None, description="The corrected answer. Required when action is 'edit'."
    )
    note: str | None = Field(default=None, description="Why, for the audit trail.")
    reviewer: str | None = None

    @model_validator(mode="after")
    def _edit_needs_answer(self) -> "ReviewDecision":
        if self.action == "edit" and not (self.answer and self.answer.strip()):
            raise ValueError("an edit must include the corrected answer")
        return self
