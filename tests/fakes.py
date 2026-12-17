"""Test doubles: scripted chat models."""

import json

from citewise.models import Completion, ModelSpec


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
