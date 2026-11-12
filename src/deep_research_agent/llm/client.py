"""OpenAI 兼容接口上的 DeepSeek 客户端。

这里直接使用 OpenAI SDK，而不是上层封装，有两个原因：
- 思考模式下带工具的请求必须完整传回 reasoning_content，否则返回 400。
- 需要拿到缓存命中等 DeepSeek 特有的用量字段。
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import openai
from openai import OpenAI

from ..config import LLMSettings

RETRYABLE_ERRORS = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    reasoning_tokens: int = 0
    calls: int = 0
    latency_seconds: float = 0.0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            cache_hit_tokens=self.cache_hit_tokens + other.cache_hit_tokens,
            cache_miss_tokens=self.cache_miss_tokens + other.cache_miss_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            calls=self.calls + other.calls,
            latency_seconds=self.latency_seconds + other.latency_seconds,
        )

    @property
    def cache_hit_rate(self) -> float | None:
        total = self.cache_hit_tokens + self.cache_miss_tokens
        return self.cache_hit_tokens / total if total else None


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    raw_arguments: str
    arguments: dict[str, Any] | None
    """参数解析结果。模型输出的 JSON 不合法时为 None，由调用方决定如何反馈给模型。"""


@dataclass(frozen=True)
class LLMResponse:
    content: str | None
    reasoning_content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    model: str | None = None
    usage: Usage = field(default_factory=Usage)

    def to_assistant_message(self) -> dict[str, Any]:
        """转成可放回下一次请求的 assistant 消息，保留 reasoning_content。"""
        message: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.reasoning_content is not None:
            message["reasoning_content"] = self.reasoning_content
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.raw_arguments},
                }
                for call in self.tool_calls
            ]
        return message


def _parse_arguments(raw: str | None) -> dict[str, Any] | None:
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _extract_usage(raw_usage: Any, latency_seconds: float) -> Usage:
    if raw_usage is None:
        return Usage(calls=1, latency_seconds=latency_seconds)
    details = getattr(raw_usage, "completion_tokens_details", None)
    return Usage(
        prompt_tokens=getattr(raw_usage, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(raw_usage, "completion_tokens", 0) or 0,
        cache_hit_tokens=getattr(raw_usage, "prompt_cache_hit_tokens", 0) or 0,
        cache_miss_tokens=getattr(raw_usage, "prompt_cache_miss_tokens", 0) or 0,
        reasoning_tokens=getattr(details, "reasoning_tokens", 0) or 0,
        calls=1,
        latency_seconds=latency_seconds,
    )


class LLMClient:
    def __init__(
        self,
        settings: LLMSettings,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        # 重试由这里统一处理，避免和 SDK 的内置重试叠加
        self._client = client or OpenAI(
            api_key=settings.api_key.get_secret_value(),
            base_url=settings.base_url,
            timeout=settings.timeout_seconds,
            max_retries=0,
        )
        self._sleep = sleep
        self._semaphore = threading.BoundedSemaphore(settings.max_concurrency)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        thinking: bool = False,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> LLMResponse:
        """调用一次模型。thinking 显式传给接口，不依赖服务端默认值。"""
        kwargs: dict[str, Any] = {
            "model": model or self.settings.model,
            "messages": messages,
            "extra_body": {"thinking": {"type": "enabled" if thinking else "disabled"}},
        }
        if tools:
            kwargs["tools"] = tools
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        with self._semaphore:
            raw, latency = self._create_with_retry(kwargs)
        return self._to_response(raw, latency)

    def _create_with_retry(self, kwargs: dict[str, Any]) -> tuple[Any, float]:
        attempt = 0
        while True:
            started = time.perf_counter()
            try:
                raw = self._client.chat.completions.create(**kwargs)
                return raw, time.perf_counter() - started
            except RETRYABLE_ERRORS:
                # 认证、参数错误不在此列，重试没有意义，直接抛出
                if attempt >= self.settings.max_retries:
                    raise
                self._sleep(min(2**attempt, 30))
                attempt += 1

    @staticmethod
    def _to_response(raw: Any, latency: float) -> LLMResponse:
        choice = raw.choices[0]
        message = choice.message
        tool_calls = [
            ToolCall(
                id=call.id,
                name=call.function.name,
                raw_arguments=call.function.arguments or "",
                arguments=_parse_arguments(call.function.arguments),
            )
            for call in (message.tool_calls or [])
        ]
        return LLMResponse(
            content=message.content,
            reasoning_content=getattr(message, "reasoning_content", None),
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason,
            model=getattr(raw, "model", None),
            usage=_extract_usage(getattr(raw, "usage", None), latency),
        )
