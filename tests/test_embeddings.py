import math

from citewise.config import EMBEDDING_DIM
from citewise.embeddings import HashEmbedder, embedding_input


def test_hash_embedder_is_deterministic_and_normalised():
    embedder = HashEmbedder()
    first, second = embedder.embed(["Background tasks run after the response"] * 2)
    assert first == second
    assert len(first) == EMBEDDING_DIM
    assert math.isclose(sum(v * v for v in first), 1.0, rel_tol=1e-9)


def test_hash_embedder_scores_word_overlap():
    embedder = HashEmbedder()
    query, related, unrelated = embedder.embed(
        ["background tasks", "run background tasks later", "cors middleware origins"]
    )

    def cosine(a, b):
        return sum(x * y for x, y in zip(a, b, strict=True))

    assert cosine(query, related) > cosine(query, unrelated)


def test_embedding_input_does_not_repeat_the_page_title():
    assert embedding_input("First Steps", "First Steps > Recap", "x") == "First Steps > Recap\n\nx"
    assert embedding_input("Form 422", "#7: Form 422 > Comment", "y").startswith("Form 422 > #7")
