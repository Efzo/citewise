"""One small interface over the chat models the agent calls.

The graph never imports a provider SDK. It asks the router for a model by
*role* ("answer" drafts the cited reply, "fast" classifies and self-checks),
and each role maps to a ``provider:model`` string from the environment, so
swapping Claude for OpenAI, or comparing the two in the eval harness, is a
config change rather than a code change.

Every call returns a :class:`Completion` with token counts, so cost per
question can be reported from the graph state without a tracing backend.
"""

import json
import re
from dataclasses import asdict, dataclass
from typing import Literal, Protocol

from pydantic import BaseModel, ValidationError

from citewise.config import Settings

Provider = Literal["anthropic", "openai"]
Role = Literal["answer", "fast"]
ROLES: tuple[Role, ...] = ("answer", "fast")


@dataclass(frozen=True)
class ModelSpec:
    provider: Provider
    model: str

    @classmethod
    def parse(cls, value: str) -> "ModelSpec":
        """Parse ``"anthropic:claude-sonnet-5-5"`` or ``"openai:gpt-4.1-mini"``."""
        provider, sep, model = value.partition(":")
        if not sep or not model or provider not in ("anthropic", "openai"):
            raise ValueError(
                f"model must look like 'anthropic:<model>' or 'openai:<model>', got {value!r}"
            )
        return cls(provider=provider, model=model)  # type: ignore[arg-type]

    def __str__(self) -> str:
        return f"{self.provider}:{self.model}"


@dataclass
class Completion:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0

    def usage(self, step: str) -> dict:
        """A row for the graph's usage log: which step spent which tokens on which model."""
        return {"step": step, **{k: v for k, v in asdict(self).items() if k != "text"}}


class ChatModel(Protocol):
    spec: ModelSpec

    def complete(self, *, system: str, prompt: str, max_tokens: int) -> Completion: ...


class AnthropicChat:
    def __init__(self, spec: ModelSpec, api_key: str, timeout: float) -> None:
        from anthropic import Anthropic  # lazy: tests never construct a real client

        self.spec = spec
        self._client = Anthropic(api_key=api_key, timeout=timeout, max_retries=2)

    def complete(self, *, system: str, prompt: str, max_tokens: int) -> Completion:
        response = self._client.messages.create(
            model=self.spec.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        return Completion(
            text=text,
            model=str(self.spec),
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )


class OpenAIChat:
    def __init__(self, spec: ModelSpec, api_key: str, timeout: float) -> None:
        from openai import OpenAI

        self.spec = spec
        self._client = OpenAI(api_key=api_key, timeout=timeout, max_retries=2)

    def complete(self, *, system: str, prompt: str, max_tokens: int) -> Completion:
        response = self._client.chat.completions.create(
            model=self.spec.model,
            max_completion_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        usage = response.usage
        return Completion(
            text=response.choices[0].message.content or "",
            model=str(self.spec),
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )


class ModelOutputError(RuntimeError):
    """The model's reply could not be parsed into the expected structure."""


_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_reply[T: BaseModel](text: str, schema: type[T]) -> T:
    """Validate a model reply against ``schema``.

    Models sometimes wrap JSON in a code fence or a sentence, so this takes the
    outermost ``{...}`` span rather than demanding a bare object.
    """
    match = _JSON_OBJECT_RE.search(text)
    if not match:
        raise ModelOutputError("reply contained no JSON object")
    try:
        return schema.model_validate(json.loads(match.group(0)))
    except (json.JSONDecodeError, ValidationError) as error:
        raise ModelOutputError(f"reply did not match {schema.__name__}: {error}") from error


class ModelRouter:
    """Maps roles to chat models and adds structured (JSON) output on top."""

    def __init__(self, models: dict[Role, ChatModel]) -> None:
        missing = [role for role in ROLES if role not in models]
        if missing:
            raise ValueError(f"no model configured for: {', '.join(missing)}")
        self._models = models

    def model(self, role: Role) -> ChatModel:
        return self._models[role]

    def complete_json[T: BaseModel](
        self, role: Role, *, system: str, prompt: str, schema: type[T], max_tokens: int = 1024
    ) -> tuple[T, list[Completion]]:
        """Ask for JSON matching ``schema``; retry once with the parse error if it doesn't.

        Returns the parsed object and every completion made, so callers can log
        the tokens spent on the retry too.
        """
        model = self._models[role]
        system = f"{system}\n\nReply with one JSON object only, no prose around it."
        first = model.complete(system=system, prompt=prompt, max_tokens=max_tokens)
        try:
            return parse_json_reply(first.text, schema), [first]
        except ModelOutputError as error:
            retry_prompt = (
                f"{prompt}\n\nYour previous reply could not be used ({error}). "
                "Reply again with a single valid JSON object."
            )
            second = model.complete(system=system, prompt=retry_prompt, max_tokens=max_tokens)
            return parse_json_reply(second.text, schema), [first, second]


def build_chat_model(spec: ModelSpec, settings: Settings) -> ChatModel:
    keys = {"anthropic": settings.anthropic_api_key, "openai": settings.openai_api_key}
    key = keys[spec.provider]
    if not key:
        raise RuntimeError(
            f"{spec.provider.upper()}_API_KEY is not set, and {spec} needs it. "
            "Set the key, or point ANSWER_MODEL / FAST_MODEL at a provider you have a key for."
        )
    chat_class = AnthropicChat if spec.provider == "anthropic" else OpenAIChat
    return chat_class(spec, key.get_secret_value(), settings.model_timeout_seconds)


def build_router(settings: Settings) -> ModelRouter:
    return ModelRouter(
        {
            "answer": build_chat_model(ModelSpec.parse(settings.answer_model), settings),
            "fast": build_chat_model(ModelSpec.parse(settings.fast_model), settings),
        }
    )
