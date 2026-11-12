"""把每一步写入 trace.jsonl，方便回放和反查。"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from langchain_core.messages import ToolMessage
from langgraph.types import Command
from pydantic import BaseModel


def to_jsonable(value: Any) -> Any:
    """作为 json.dumps 的 default。"""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


class TraceWriter:
    """逐行追加，中途崩溃时已写入的内容不会丢失。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._step = 0

    def record(self, event: str, **fields: Any) -> None:
        with self._lock:
            self._step += 1
            entry = {"step": self._step, "time": time.time(), "event": event, **fields}
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, ensure_ascii=False, default=to_jsonable) + "\n")


def _tool_output(result: Any) -> Any:
    if isinstance(result, ToolMessage):
        return result.content
    if isinstance(result, Command):
        messages = (result.update or {}).get("messages", []) if isinstance(result.update, dict) else []
        return messages[0].content if messages else None
    return str(result)


def make_trace_wrapper(trace: TraceWriter, paper_id: str | None = None) -> Callable:
    """作为 ToolNode 的 wrap_tool_call，记录每次工具调用的参数、结果和耗时。"""

    def wrapper(request, execute):
        started = time.perf_counter()
        call = request.tool_call
        try:
            result = execute(request)
        except Exception as error:
            trace.record(
                "tool_error",
                paper_id=paper_id,
                tool=call["name"],
                tool_call_id=call["id"],
                args=call["args"],
                seconds=round(time.perf_counter() - started, 4),
                error=f"{type(error).__name__}: {error}",
            )
            raise
        trace.record(
            "tool_call",
            paper_id=paper_id,
            tool=call["name"],
            tool_call_id=call["id"],
            args=call["args"],
            seconds=round(time.perf_counter() - started, 4),
            output=_tool_output(result),
        )
        return result

    return wrapper
