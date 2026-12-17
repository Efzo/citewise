from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from citewise.config import Settings
from citewise.models import ModelOutputError, ModelRouter, ModelSpec, build_router
from citewise.models.router import AnthropicChat, OpenAIChat, parse_json_reply
from tests.fakes import FakeChatModel


class Reply(BaseModel):
    ok: bool
    note: str = ""


def test_model_spec_parses_provider_and_model():
    spec = ModelSpec.parse("anthropic:claude-haiku-5-5")
    assert spec == ModelSpec("anthropic", "claude-haiku-5-5")
    assert str(spec) == "anthropic:claude-haiku-5-5"
    assert ModelSpec.parse("openai:gpt-4.1-mini").provider == "openai"


@pytest.mark.parametrize("value", ["claude-haiku-5-5", "google:gemini", "openai:", ":model"])
def test_model_spec_rejects_bad_values(value):
    with pytest.raises(ValueError):
        ModelSpec.parse(value)


@pytest.mark.parametrize(
    "text",
    [
        '{"ok": true}',
        '```json\n{"ok": true}\n```',
        'Here you go:\n{"ok": true, "note": "has } brace"}\nThanks.',
    ],
)
def test_parse_json_reply_tolerates_wrapping(text):
    assert parse_json_reply(text, Reply).ok is True


@pytest.mark.parametrize("text", ["no json here", "{not json}", '{"note": "missing ok"}'])
def test_parse_json_reply_rejects_unusable_replies(text):
    with pytest.raises(ModelOutputError):
        parse_json_reply(text, Reply)


def test_complete_json_retries_once_and_reports_both_calls():
    model = FakeChatModel("sorry, no", {"ok": True})
    router = ModelRouter({"answer": model, "fast": FakeChatModel()})

    result, completions = router.complete_json("answer", system="s", prompt="p", schema=Reply)

    assert result.ok is True
    assert len(completions) == 2
    assert "could not be used" in model.calls[1]["prompt"]
    assert "one JSON object" in model.calls[0]["system"]


def test_complete_json_gives_up_after_the_retry():
    router = ModelRouter({"answer": FakeChatModel("nope", "still no"), "fast": FakeChatModel()})
    with pytest.raises(ModelOutputError):
        router.complete_json("answer", system="s", prompt="p", schema=Reply)


def test_router_needs_every_role():
    with pytest.raises(ValueError, match="fast"):
        ModelRouter({"answer": FakeChatModel()})


def test_build_router_names_the_missing_key():
    settings = Settings(_env_file=None, anthropic_api_key=None, openai_api_key=None)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        build_router(settings)


def test_build_router_routes_each_role_to_its_provider():
    settings = Settings(
        _env_file=None,
        answer_model="anthropic:claude-sonnet-5-5",
        fast_model="openai:gpt-4.1-mini",
        anthropic_api_key="test-anthropic",
        openai_api_key="test-openai",
    )
    router = build_router(settings)
    assert isinstance(router.model("answer"), AnthropicChat)
    assert isinstance(router.model("fast"), OpenAIChat)


def test_anthropic_chat_maps_the_request_and_usage():
    chat = AnthropicChat(ModelSpec("anthropic", "claude-haiku-5-5"), "key", timeout=5)
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text='{"ok": true}')],
            usage=SimpleNamespace(input_tokens=11, output_tokens=7),
        )

    chat._client = SimpleNamespace(messages=SimpleNamespace(create=create))
    completion = chat.complete(system="sys", prompt="hi", max_tokens=50)

    assert sent["system"] == "sys"
    assert sent["messages"] == [{"role": "user", "content": "hi"}]
    assert sent["model"] == "claude-haiku-5-5"
    assert (completion.text, completion.input_tokens, completion.output_tokens) == (
        '{"ok": true}',
        11,
        7,
    )


def test_openai_chat_maps_the_request_and_usage():
    chat = OpenAIChat(ModelSpec("openai", "gpt-4.1-mini"), "key", timeout=5)
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2),
        )

    chat._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    completion = chat.complete(system="sys", prompt="hi", max_tokens=50)

    assert sent["messages"][0] == {"role": "system", "content": "sys"}
    assert sent["max_completion_tokens"] == 50
    assert completion.model == "openai:gpt-4.1-mini"
    assert completion.usage("draft") == {
        "step": "draft",
        "model": "openai:gpt-4.1-mini",
        "input_tokens": 3,
        "output_tokens": 2,
    }
