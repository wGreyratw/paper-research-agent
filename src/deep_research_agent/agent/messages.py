"""LangChain 消息和 OpenAI 格式之间的转换。

- 原样保留 reasoning_content：思考模式下带工具的请求必须传回，否则返回 400。
- 原样保留工具参数的原始文本：重新序列化可能改变前缀，导致缓存失效。
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage

from ..llm.client import LLMResponse

RAW_ARGUMENTS_KEY = "raw_tool_arguments"
REASONING_KEY = "reasoning_content"


def response_to_message(response: LLMResponse) -> AIMessage:
    additional: dict[str, Any] = {}
    if response.reasoning_content is not None:
        additional[REASONING_KEY] = response.reasoning_content
    if response.tool_calls:
        additional[RAW_ARGUMENTS_KEY] = {call.id: call.raw_arguments for call in response.tool_calls}
    return AIMessage(
        content=response.content or "",
        additional_kwargs=additional,
        tool_calls=[
            # 参数不是合法 JSON 时传空参数，ToolNode 的校验错误会告诉模型缺少哪些参数
            {"name": call.name, "args": call.arguments or {}, "id": call.id, "type": "tool_call"}
            for call in response.tool_calls
        ],
    )


def to_openai_messages(messages: list[AnyMessage]) -> list[dict[str, Any]]:
    return [_convert(message) for message in messages]


def _convert(message: AnyMessage) -> dict[str, Any]:
    if isinstance(message, SystemMessage):
        return {"role": "system", "content": message.content}
    if isinstance(message, HumanMessage):
        return {"role": "user", "content": message.content}
    if isinstance(message, ToolMessage):
        return {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}
    if isinstance(message, AIMessage):
        return _convert_ai(message)
    raise TypeError(f"不支持的消息类型：{type(message).__name__}")


def _convert_ai(message: AIMessage) -> dict[str, Any]:
    converted: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
    reasoning = message.additional_kwargs.get(REASONING_KEY)
    if reasoning is not None:
        converted[REASONING_KEY] = reasoning
    if message.tool_calls:
        raw = message.additional_kwargs.get(RAW_ARGUMENTS_KEY, {})
        converted["tool_calls"] = [
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": raw.get(call["id"], json.dumps(call["args"]))},
            }
            for call in message.tool_calls
        ]
    return converted
