"""Framework registry helpers used when searching."""

from citewise.agent.retriever import embedding_text
from citewise.frameworks import expand_query, get_framework


def test_expand_query_adds_the_docs_word_for_a_renamed_feature():
    nextjs = get_framework("nextjs")
    assert expand_query("middleware redirect signed out", nextjs) == (
        "middleware redirect signed out proxy"
    )
    assert expand_query("proxy middleware redirect", nextjs) == "proxy middleware redirect"
    assert expand_query("revalidatePath mutation", nextjs) == "revalidatePath mutation"
    # Other frameworks keep "middleware" as it is.
    assert expand_query("middleware CORS", get_framework("fastapi")) == "middleware CORS"


def test_embedding_text_keeps_the_question_as_asked():
    assert embedding_text("BackgroundTasks", None) == "BackgroundTasks"
    assert embedding_text("q", "q") == "q"
    assert embedding_text("response_model filter", "Why are fields missing?") == (
        "Why are fields missing?\nresponse_model filter"
    )
