"""按 token 用量估算成本。价格会变化，结果只作估算，以平台账单为准。"""

from __future__ import annotations

from dataclasses import dataclass

from ..llm.client import Usage


@dataclass(frozen=True)
class Pricing:
    """每百万 token 的美元价格。"""

    input_cache_hit: float
    input_cache_miss: float
    output: float


# 2026-11-05 查阅的 deepseek-flash 高峰价格。按高峰价估算，结果偏保守。
DEEPSEEK_FLASH_PEAK = Pricing(input_cache_hit=0.006, input_cache_miss=0.3, output=1.2)


def estimate_cost(usage: Usage, pricing: Pricing = DEEPSEEK_FLASH_PEAK) -> float:
    reported = usage.cache_hit_tokens + usage.cache_miss_tokens
    # 接口没有返回缓存字段时，全部按未命中计算
    miss = usage.cache_miss_tokens if reported else usage.prompt_tokens
    return (
        usage.cache_hit_tokens * pricing.input_cache_hit
        + miss * pricing.input_cache_miss
        + usage.completion_tokens * pricing.output
    ) / 1_000_000
