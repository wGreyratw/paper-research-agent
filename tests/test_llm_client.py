from types import SimpleNamespace as NS

import httpx
import openai
import pytest
from pydantic import SecretStr

from deep_research_agent.config import LLMSettings
from deep_research_agent.llm import LLMClient, Usage


def make_raw(content="ok", reasoning=None, tool_calls=None, usage=None):
    message = NS(content=content, reasoning_content=reasoning, tool_calls=tool_calls)
    return NS(
        choices=[NS(message=message, finish_reason="stop")],
        model="deepseek-flash",
        usage=usage,
    )


def make_tool_call(arguments='{"paper_id": "paper_002"}'):
    return NS(id="call_1", function=NS(name="lookup", arguments=arguments))


class FakeCompletions:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def make_client(results, max_retries=2):
    completions = FakeCompletions(results)
    fake = NS(chat=NS(completions=completions))
    sleeps = []
    settings = LLMSettings(api_key=SecretStr("test"), max_retries=max_retries)
    return LLMClient(settings, client=fake, sleep=sleeps.append), completions, sleeps


def http_error(cls, status):
    request = httpx.Request("POST", "https://example.test")
    response = httpx.Response(status, request=request)
    return cls("error", response=response, body=None)


def test_thinking_is_explicitly_disabled_by_default():
    client, completions, _ = make_client([make_raw()])
    client.chat([{"role": "user", "content": "hi"}])
    assert completions.calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}


def test_thinking_can_be_enabled():
    client, completions, _ = make_client([make_raw()])
    client.chat([{"role": "user", "content": "hi"}], thinking=True)
    assert completions.calls[0]["extra_body"] == {"thinking": {"type": "enabled"}}


def test_json_mode_and_tools_are_passed_only_when_requested():
    client, completions, _ = make_client([make_raw(), make_raw()])
    client.chat([{"role": "user", "content": "hi"}])
    assert "response_format" not in completions.calls[0]
    assert "tools" not in completions.calls[0]

    tools = [{"type": "function", "function": {"name": "x", "parameters": {}}}]
    client.chat([{"role": "user", "content": "hi"}], json_mode=True, tools=tools)
    assert completions.calls[1]["response_format"] == {"type": "json_object"}
    assert completions.calls[1]["tools"] == tools


def test_reasoning_and_tool_calls_survive_round_trip():
    client, _, _ = make_client([make_raw(content=None, reasoning="思考", tool_calls=[make_tool_call()])])
    response = client.chat([{"role": "user", "content": "hi"}])

    assert response.tool_calls[0].arguments == {"paper_id": "paper_002"}
    message = response.to_assistant_message()
    assert message["reasoning_content"] == "思考"
    assert message["tool_calls"][0]["function"]["name"] == "lookup"
    assert message["tool_calls"][0]["function"]["arguments"] == '{"paper_id": "paper_002"}'


def test_message_omits_reasoning_when_absent():
    client, _, _ = make_client([make_raw()])
    assert "reasoning_content" not in client.chat([]).to_assistant_message()


@pytest.mark.parametrize("bad", ["{not json", '["a", "list"]'])
def test_invalid_tool_arguments_are_kept_raw(bad):
    client, _, _ = make_client([make_raw(content=None, tool_calls=[make_tool_call(bad)])])
    call = client.chat([]).tool_calls[0]
    assert call.arguments is None
    assert call.raw_arguments == bad


def test_usage_includes_cache_and_reasoning_tokens():
    usage = NS(
        prompt_tokens=100,
        completion_tokens=20,
        prompt_cache_hit_tokens=80,
        prompt_cache_miss_tokens=20,
        completion_tokens_details=NS(reasoning_tokens=5),
    )
    client, _, _ = make_client([make_raw(usage=usage)])
    result = client.chat([]).usage
    assert (result.prompt_tokens, result.completion_tokens) == (100, 20)
    assert (result.cache_hit_tokens, result.cache_miss_tokens) == (80, 20)
    assert result.reasoning_tokens == 5
    assert result.calls == 1
    assert result.cache_hit_rate == 0.8


def test_usage_can_be_summed():
    total = Usage(prompt_tokens=1, calls=1, cache_hit_tokens=1) + Usage(
        prompt_tokens=2, calls=1, cache_miss_tokens=3
    )
    assert total.prompt_tokens == 3
    assert total.calls == 2
    assert total.cache_hit_rate == 0.25
    assert Usage().cache_hit_rate is None


def test_retryable_error_backs_off_then_succeeds():
    client, completions, sleeps = make_client(
        [http_error(openai.RateLimitError, 429), http_error(openai.InternalServerError, 500), make_raw()]
    )
    assert client.chat([]).content == "ok"
    assert len(completions.calls) == 3
    assert sleeps == [1, 2]


def test_retry_limit_raises_last_error():
    client, completions, _ = make_client(
        [http_error(openai.RateLimitError, 429) for _ in range(3)], max_retries=2
    )
    with pytest.raises(openai.RateLimitError):
        client.chat([])
    assert len(completions.calls) == 3


@pytest.mark.parametrize(
    "error",
    [http_error(openai.AuthenticationError, 401), http_error(openai.BadRequestError, 400)],
)
def test_non_retryable_error_raises_immediately(error):
    client, completions, sleeps = make_client([error, make_raw()])
    with pytest.raises(type(error)):
        client.chat([])
    assert len(completions.calls) == 1
    assert sleeps == []
