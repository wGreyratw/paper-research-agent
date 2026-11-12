"""让模型输出符合 schema 的 JSON。不合法时把错误告诉模型，再试一次。"""

from __future__ import annotations

from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .client import RETRYABLE_ERRORS, LLMClient, Usage

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """模型调用失败，或多次返回不合法的结果。认证和参数错误不在此列，会直接抛出。"""

    def __init__(self, message: str, usage: Usage) -> None:
        super().__init__(message)
        self.usage = usage


def chat_structured(
    llm: LLMClient,
    system: str,
    user: str,
    schema: type[T],
    *,
    thinking: bool = True,
    max_attempts: int = 2,
) -> tuple[T, Usage]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    usage = Usage()
    last_error = ""
    for _ in range(max_attempts):
        try:
            response = llm.chat(messages, json_mode=True, thinking=thinking)
        except RETRYABLE_ERRORS as error:
            raise StructuredOutputError(f"{type(error).__name__}: {error}", usage) from error
        usage += response.usage
        try:
            return schema.model_validate_json(response.content or ""), usage
        except ValidationError as error:
            last_error = str(error)[:500]
            messages.append({"role": "assistant", "content": response.content or ""})
            messages.append({"role": "user", "content": f"That was not valid: {last_error}\nOutput only corrected JSON."})
    raise StructuredOutputError(f"输出不合法：{last_error}", usage)
