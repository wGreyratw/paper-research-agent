"""真实调用 DeepSeek，确认工具循环可用。会产生少量费用。

覆盖三种情况：
1. 关闭思考模式的工具循环（第一版 llm 节点的用法）
2. 开启思考模式的工具循环（必须传回 reasoning_content）
3. 不带工具的 JSON 输出（规划、判定等节点的用法）

只打印结果和用量，不打印配置和密钥。
"""

from __future__ import annotations

import json
import sys

from deep_research_agent.config import MissingApiKeyError, load_llm_settings
from deep_research_agent.llm import LLMClient, Usage

# 这个值模型猜不出来，只有真正调用工具才能答对
SECRET_PAGE = 417

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_page",
            "description": "Look up which page of a paper discusses future work.",
            "parameters": {
                "type": "object",
                "properties": {"paper_id": {"type": "string", "description": "Paper ID"}},
                "required": ["paper_id"],
            },
        },
    }
]


def run_tool_loop(client: LLMClient, thinking: bool) -> tuple[bool, Usage, str | None]:
    messages = [
        {"role": "system", "content": "Use the provided tools. Do not guess."},
        {"role": "user", "content": "Which page of paper_002 discusses future work? Reply with the number."},
    ]
    first = client.chat(messages, tools=TOOLS, thinking=thinking)
    usage = first.usage
    if not first.tool_calls:
        return False, usage, first.model

    messages.append(first.to_assistant_message())
    for call in first.tool_calls:
        if call.name != "lookup_page" or call.arguments is None:
            return False, usage, first.model
        messages.append(
            {"role": "tool", "tool_call_id": call.id, "content": json.dumps({"page": SECRET_PAGE})}
        )

    second = client.chat(messages, tools=TOOLS, thinking=thinking)
    usage += second.usage
    passed = not second.tool_calls and str(SECRET_PAGE) in (second.content or "")
    if thinking and first.reasoning_content is None:
        passed = False
    return passed, usage, second.model


def run_json_mode(client: LLMClient) -> tuple[bool, Usage, str | None]:
    response = client.chat(
        [
            {"role": "system", "content": 'Output JSON only, in the form {"answer": <number>}.'},
            {"role": "user", "content": "What is 2 + 3?"},
        ],
        json_mode=True,
    )
    try:
        passed = json.loads(response.content or "").get("answer") == 5
    except (json.JSONDecodeError, AttributeError):
        passed = False
    return passed, response.usage, response.model


def main() -> int:
    try:
        client = LLMClient(load_llm_settings())
    except MissingApiKeyError as error:
        print(error)
        return 2

    checks = {
        "工具循环（关闭思考）": lambda: run_tool_loop(client, thinking=False),
        "工具循环（开启思考）": lambda: run_tool_loop(client, thinking=True),
        "JSON 输出": lambda: run_json_mode(client),
    }
    all_passed = True
    total = Usage()
    for name, check in checks.items():
        passed, usage, model = check()
        total += usage
        all_passed = all_passed and passed
        print(
            f"{'通过' if passed else '失败'} | {name} | model={model} | calls={usage.calls} | "
            f"prompt={usage.prompt_tokens} completion={usage.completion_tokens} "
            f"reasoning={usage.reasoning_tokens} cache_hit={usage.cache_hit_tokens} | "
            f"{usage.latency_seconds:.1f}s"
        )
    print(f"合计：{total.calls} 次调用，{total.prompt_tokens + total.completion_tokens} token")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
