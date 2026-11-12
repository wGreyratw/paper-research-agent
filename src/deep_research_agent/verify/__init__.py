"""结论核验：代码硬校验和独立 LLM 判定。"""

from .hard_checks import (
    HardCheckFailure,
    build_evidence_context,
    check_negation,
    check_numbers,
    extract_numbers,
    normalize_for_match,
    quote_in_text,
    run_hard_checks,
)
from .judge import Judge, JudgeResult, JudgeUnavailable

__all__ = [
    "HardCheckFailure",
    "Judge",
    "JudgeResult",
    "JudgeUnavailable",
    "build_evidence_context",
    "check_negation",
    "check_numbers",
    "extract_numbers",
    "normalize_for_match",
    "quote_in_text",
    "run_hard_checks",
]
