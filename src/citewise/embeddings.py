"""Embedding providers behind one small interface.

The OpenAI provider is the real one. The hash provider is a deterministic,
offline stand-in (feature hashing of word tokens) so the pipeline and the
database tests run with no API key and no cost. It captures word overlap only,
so never use it to judge retrieval quality.
"""

import hashlib
import math
import re
from typing import Protocol

from citewise.config import EMBEDDING_DIM, Settings

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder:
    model = "hash-v1"

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in _TOKEN_RE.findall(text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[bucket] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class OpenAIEmbedder:
    def __init__(self, model: str, api_key: str, dim: int = EMBEDDING_DIM) -> None:
        from openai import OpenAI  # imported lazily so tests never need the SDK configured

        self.model = model
        self.dim = dim
        self._client = OpenAI(api_key=api_key)

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(
            model=self.model, input=texts, dimensions=self.dim
        )
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


def get_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "hash":
        return HashEmbedder()
    if not settings.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Set it, or use EMBEDDING_PROVIDER=hash for offline checks."
        )
    return OpenAIEmbedder(settings.embedding_model, settings.openai_api_key.get_secret_value())


def embedding_input(title: str, heading: str, content: str) -> str:
    """What gets embedded: the chunk plus where it sits, so a bare code sample
    still lands near questions about its page."""
    if heading.startswith(title):
        context = heading  # docs pages: the H1 already opens the heading path
    else:
        context = " > ".join(part for part in (title, heading) if part)
    return f"{context}\n\n{content}" if context else content
