"""任务、结论和核验结果。任务状态不单独存储，始终由这些记录推导。"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class VerdictStatus(str, Enum):
    SUPPORTED = "supported"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"
    NOT_LLM_VERIFIED = "not_llm_verified"
    """通过了代码硬校验，但判定模型不可用。不进入正式回答。"""


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_REVIEW = "in_review"
    COMPLETED = "completed"
    NOT_FOUND = "not_found"
    NEEDS_REVIEW = "needs_review"
    INCOMPLETE = "incomplete"


class Task(BaseModel):
    task_id: str
    paper_id: str
    sub_question_id: str
    question: str


class Finding(BaseModel):
    finding_id: str
    task_id: str
    paper_id: str
    claim: str
    quote: str
    chunk_ids: list[str]
    page_start: int
    page_end: int
    value: str | None = None
    supersedes: str | None = None


class Verdict(BaseModel):
    finding_id: str
    status: VerdictStatus
    reason: str
    layer: str
    """hard_check 或 llm_judge。"""


class NotFoundRecord(BaseModel):
    task_id: str
    reason: str
    queries: list[str] = Field(default_factory=list)


class SearchRecord(BaseModel):
    task_id: str
    query: str
    section: str | None = None
    chunk_ids: list[str] = Field(default_factory=list)
    filter_relaxed: bool = False
