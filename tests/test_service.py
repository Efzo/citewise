"""The service layer: one thread per question, the review queue, and safe decisions."""

import pytest

from citewise.agent import InvalidDecision, ReviewAlreadyDecided, ReviewDecision, ReviewNotFound
from tests.fakes import CONFIDENT, GOOD_DRAFT, IN_SCOPE, UNSURE, InMemoryReviewStore, make_agent


def test_confident_answer_is_not_queued():
    agent, *_ = make_agent(fast=[IN_SCOPE, CONFIDENT], answer=[GOOD_DRAFT])
    result = agent.ask("How do I run code after the response?")

    assert result.status == "answered"
    assert result.answer == GOOD_DRAFT["answer"]
    assert result.confidence == CONFIDENT["confidence"]
    assert agent.reviews.list() == []
    assert agent.get(result.thread_id) == result


def test_each_question_gets_its_own_thread():
    agent, *_ = make_agent(
        fast=[IN_SCOPE, CONFIDENT, IN_SCOPE, CONFIDENT], answer=[GOOD_DRAFT, GOOD_DRAFT]
    )
    assert agent.ask("first?").thread_id != agent.ask("second?").thread_id


def test_unsure_answer_is_queued_and_hidden_until_decided():
    agent, *_ = make_agent(fast=[IN_SCOPE, UNSURE], answer=[GOOD_DRAFT])
    result = agent.ask("How do I run code after the response?")

    assert result.status == "pending_review"
    assert result.answer is None
    assert result.review_reasons == ["low_confidence"]
    assert result.confidence == UNSURE["confidence"]
    [record] = agent.reviews.list()
    assert record.thread_id == result.thread_id
    assert record.request["draft"] == GOOD_DRAFT["answer"]


def test_decision_resumes_the_run_and_closes_the_review():
    agent, *_ = make_agent(fast=[IN_SCOPE, UNSURE], answer=[GOOD_DRAFT])
    thread_id = agent.ask("question?").thread_id

    result = agent.decide(thread_id, ReviewDecision(action="approve", reviewer="efosa"))

    assert result.status == "approved"
    assert result.answer == GOOD_DRAFT["answer"]
    record = agent.reviews.get(thread_id)
    assert record.status == "approved"
    assert record.decision["reviewer"] == "efosa"
    assert agent.get(thread_id).status == "approved"


def test_a_review_can_only_be_decided_once():
    agent, *_ = make_agent(fast=[IN_SCOPE, UNSURE], answer=[GOOD_DRAFT])
    thread_id = agent.ask("question?").thread_id
    agent.decide(thread_id, ReviewDecision(action="reject"))

    with pytest.raises(ReviewAlreadyDecided):
        agent.decide(thread_id, ReviewDecision(action="approve"))


def test_unknown_review_is_not_found():
    agent, *_ = make_agent(fast=[])
    with pytest.raises(ReviewNotFound):
        agent.decide("nope", ReviewDecision(action="approve"))
    assert agent.get("nope") is None


def test_approving_an_empty_draft_is_refused_and_the_review_stays_open():
    agent, *_ = make_agent(fast=[IN_SCOPE], passages=[])
    thread_id = agent.ask("question?").thread_id

    with pytest.raises(InvalidDecision):
        agent.decide(thread_id, ReviewDecision(action="approve"))
    assert agent.reviews.get(thread_id).status == "pending"

    result = agent.decide(thread_id, ReviewDecision(action="edit", answer="Use a lifespan [1]."))
    assert result.status == "edited"
    assert result.citations == []  # nothing was retrieved, so [1] points nowhere


def test_failed_resume_puts_the_review_back_in_the_queue():
    reviews = InMemoryReviewStore()
    agent, *_ = make_agent(fast=[IN_SCOPE, UNSURE], answer=[GOOD_DRAFT], reviews=reviews)
    thread_id = agent.ask("question?").thread_id

    def broken_invoke(*args, **kwargs):
        raise ConnectionError("database went away")

    real_invoke = agent.graph.invoke
    agent.graph.invoke = broken_invoke
    with pytest.raises(ConnectionError):
        agent.decide(thread_id, ReviewDecision(action="approve"))
    assert reviews.get(thread_id).status == "pending"

    agent.graph.invoke = real_invoke
    assert agent.decide(thread_id, ReviewDecision(action="approve")).status == "approved"


def test_edit_needs_an_answer():
    with pytest.raises(ValueError, match="corrected answer"):
        ReviewDecision(action="edit", answer="   ")
