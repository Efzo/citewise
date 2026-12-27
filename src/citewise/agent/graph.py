"""The Citewise agent as a LangGraph state graph.

    START -> classify -> retrieve -> draft -> self_check -> finalize -> END
                |            |          |          |
                |            +----------+----------+--> human_review -> finalize
                +--> finalize (off-topic)

Each node reads the state and returns only the keys it changes. Routing lives
in small ``route_*`` functions so every branch can be unit tested without a
model. The human review node calls ``interrupt()``: the run stops there, the
checkpointer saves the state under the run's ``thread_id``, and a reviewer's
decision later resumes it with ``Command(resume=...)``, possibly in another
process. That is why production uses the Postgres checkpointer: an in-memory
one would lose every paused review on a restart or a serverless cold start.
"""

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from citewise.agent import prompts
from citewise.agent.retriever import Retriever
from citewise.agent.state import (
    AgentState,
    Citation,
    Classification,
    Draft,
    Passage,
    ReviewDecision,
    ReviewReason,
    SelfCheck,
)
from citewise.frameworks import (
    DEFAULT_FRAMEWORK,
    FRAMEWORKS,
    Framework,
    expand_query,
    get_framework,
    mentioned_framework,
)
from citewise.models import Completion, ModelOutputError, ModelRouter

log = logging.getLogger(__name__)

REJECTED_ANSWER = (
    "I couldn't find an answer I'm confident in, and a reviewer agreed it shouldn't be "
    "sent as is. The FastAPI GitHub Discussions are the best place to ask next."
)


@dataclass(frozen=True)
class AgentConfig:
    review_confidence_threshold: float = 0.7
    # Output token limits per step. They include the model's thinking, which
    # current Claude models do before every reply, so they are far above the
    # size of the JSON each step returns. A limit spent on thinking leaves no
    # reply at all: that is what made every self-check fail at 600.
    draft_max_tokens: int = 8000
    check_max_tokens: int = 4000
    classify_max_tokens: int = 2000


# Citation markers -----------------------------------------------------------

_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
_MARKER_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def cited_numbers(answer: str) -> list[int]:
    """Passage numbers cited as ``[2]`` or ``[1, 3]``, in first-seen order.

    Code is stripped first so ``items[0]`` in an example isn't read as a citation.
    """
    prose = _INLINE_CODE_RE.sub("", _FENCED_CODE_RE.sub("", answer))
    seen: dict[int, None] = {}
    for group in _MARKER_RE.findall(prose):
        for number in group.split(","):
            seen.setdefault(int(number), None)
    return list(seen)


def with_example(result: Draft, passages: list[Passage], framework: Framework) -> str:
    """The draft's answer, with its model-written example appended as a labelled block.

    The example only counts if it names passages that exist; one built from nothing
    would be the model's memory dressed up as the docs.
    """
    answer = result.answer.strip()
    example = result.example
    if not result.answerable or example is None or not example.code.strip():
        return answer
    valid = {passage["number"] for passage in passages}
    based_on = list(dict.fromkeys(n for n in example.based_on if n in valid))
    if not based_on:
        return answer
    language = (example.language or framework.language).strip().lower().split()[0]
    block = prompts.illustration_block(example.code, language, based_on)
    return f"{answer}\n\n{block}"


def build_citations(numbers: Iterable[int], passages: list[Passage]) -> list[Citation]:
    by_number = {passage["number"]: passage for passage in passages}
    return [
        Citation(
            number=number,
            source=by_number[number]["source"],
            title=by_number[number]["title"],
            heading=by_number[number]["heading"],
            url=by_number[number]["url"],
        )
        for number in numbers
        if number in by_number
    ]


def _usage(step: str, completions: list[Completion]) -> list[dict]:
    return [completion.usage(step) for completion in completions]


# Routing ----------------------------------------------------------------------


def framework_of(state: AgentState) -> Framework:
    return get_framework(state.get("framework") or DEFAULT_FRAMEWORK)


def route_after_classify(state: AgentState) -> str:
    return "retrieve" if state["category"] == "in_scope" else "finalize"


def route_after_retrieve(state: AgentState) -> str:
    return "draft" if state["passages"] else "human_review"


def route_after_draft(state: AgentState) -> str:
    return "self_check" if state["answerable"] else "human_review"


def route_after_check(state: AgentState) -> str:
    return "human_review" if state["review_reasons"] else "finalize"


# Graph --------------------------------------------------------------------------


def build_graph(
    router: ModelRouter,
    retriever: Retriever,
    checkpointer: BaseCheckpointSaver,
    config: AgentConfig | None = None,
) -> CompiledStateGraph:
    """Compile the agent. Dependencies are passed in, so tests can use fakes."""
    config = config or AgentConfig()

    def classify(state: AgentState) -> dict:
        question = state["question"]
        try:
            result, completions = router.complete_json(
                "fast",
                system=prompts.classify_system(framework_of(state)),
                prompt=prompts.classify_prompt(question),
                schema=Classification,
                max_tokens=config.classify_max_tokens,
            )
        except ModelOutputError as error:
            # Routing is not worth failing a run over: search with the raw question.
            log.warning("classify output unusable (%s); treating the question as in scope", error)
            return {"category": "in_scope", "search_query": question}
        suggestion = None
        if result.category == "off_topic":
            current = framework_of(state).key
            suggestion = result.other_framework
            if suggestion not in FRAMEWORKS or suggestion == current:
                # The model may leave it out; a question that names a framework is clear enough.
                suggestion = mentioned_framework(question, exclude=current)
        return {
            "category": result.category,
            "search_query": result.search_query.strip() or question,
            "suggested_framework": suggestion,
            "usage": _usage("classify", completions),
        }

    def retrieve(state: AgentState) -> dict:
        framework = framework_of(state)
        query = expand_query(state.get("search_query") or state["question"], framework)
        passages = retriever.retrieve(query, framework.key, question=state["question"])
        return {
            "passages": passages,
            "review_reasons": [] if passages else ["no_passages"],
        }

    def draft(state: AgentState) -> dict:
        result, completions = router.complete_json(
            "answer",
            system=prompts.draft_system(framework_of(state)),
            prompt=prompts.draft_prompt(state["question"], state["passages"]),
            schema=Draft,
            max_tokens=config.draft_max_tokens,
        )
        answer = with_example(result, state["passages"], framework_of(state))
        return {
            "draft": answer,
            "answerable": result.answerable,
            "citations": build_citations(cited_numbers(answer), state["passages"]),
            "review_reasons": [] if result.answerable else ["model_unanswerable"],
            "usage": _usage("draft", completions),
        }

    def self_check(state: AgentState) -> dict:
        # Cheap, deterministic checks first: no point paying a model to judge an
        # answer that cites nothing or cites passages that don't exist.
        numbers = cited_numbers(state["draft"])
        valid = {passage["number"] for passage in state["passages"]}
        reasons: list[ReviewReason] = []
        if not numbers:
            reasons.append("missing_citations")
        if any(number not in valid for number in numbers):
            reasons.append("invalid_citations")
        if reasons:
            return {"check": {"skipped": True}, "review_reasons": reasons}

        try:
            result, completions = router.complete_json(
                "fast",
                system=prompts.check_system(framework_of(state)),
                prompt=prompts.check_prompt(state["question"], state["passages"], state["draft"]),
                schema=SelfCheck,
                max_tokens=config.check_max_tokens,
            )
        except ModelOutputError as error:
            log.warning("self-check output unusable: %s", error)
            return {"check": {"error": str(error)}, "review_reasons": ["check_failed"]}

        # Minor issues stay on record for reviewers but don't hold an answer: holding
        # every answer over a paraphrase or a missing nuance made the demo useless.
        if not result.supported or result.major_issues:
            reasons.append("unsupported_claims")
        if result.confidence < config.review_confidence_threshold:
            reasons.append("low_confidence")
        return {
            "check": result.model_dump(),
            "review_reasons": reasons,
            "usage": _usage("self_check", completions),
        }

    def human_review(state: AgentState) -> dict:
        # Everything before interrupt() re-runs when the graph resumes, so this
        # node does no I/O: it only builds the request and reads the decision.
        request = {
            "question": state["question"],
            "framework": framework_of(state).key,
            "draft": state.get("draft", ""),
            "citations": state.get("citations", []),
            "passages": state.get("passages", []),
            "check": state.get("check", {}),
            "reasons": state.get("review_reasons", []),
        }
        decision = interrupt(request, response_schema=ReviewDecision)
        return {"review": decision.model_dump()}

    def finalize(state: AgentState) -> dict:
        if state.get("category") == "off_topic":
            suggestion = state.get("suggested_framework")
            answer = prompts.declined_answer(
                framework_of(state), get_framework(suggestion) if suggestion else None
            )
            return {"status": "declined", "answer": answer, "citations": []}

        review = state.get("review")
        if review is None:
            return {"status": "answered", "answer": state["draft"]}
        if review["action"] == "approve":
            return {"status": "approved", "answer": state["draft"]}
        if review["action"] == "edit":
            # Keep only the citations the edited answer still refers to.
            edited = review["answer"].strip()
            citations = build_citations(cited_numbers(edited), state.get("passages", []))
            return {"status": "edited", "answer": edited, "citations": citations}
        return {"status": "rejected", "answer": REJECTED_ANSWER, "citations": []}

    graph = StateGraph(AgentState)
    graph.add_node("classify", classify)
    graph.add_node("retrieve", retrieve)
    graph.add_node("draft", draft)
    graph.add_node("self_check", self_check)
    graph.add_node("human_review", human_review)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", route_after_classify, ["retrieve", "finalize"])
    graph.add_conditional_edges("retrieve", route_after_retrieve, ["draft", "human_review"])
    graph.add_conditional_edges("draft", route_after_draft, ["self_check", "human_review"])
    graph.add_conditional_edges("self_check", route_after_check, ["finalize", "human_review"])
    graph.add_edge("human_review", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer)
