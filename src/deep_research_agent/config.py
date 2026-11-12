"""运行配置。密钥用 SecretStr 保存，避免被日志或快照意外写出。"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"


class MissingApiKeyError(RuntimeError):
    """没有配置 DEEPSEEK_API_KEY。"""


class LLMSettings(BaseModel):
    api_key: SecretStr
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    max_retries: int = Field(default=4, ge=0)
    timeout_seconds: float = Field(default=120.0, gt=0)
    max_concurrency: int = Field(default=8, ge=1)

    def snapshot(self) -> dict:
        """可安全写入运行目录的配置，不含密钥。"""
        return self.model_dump(exclude={"api_key"})


def load_llm_settings(env_file: str | Path | None = ".env") -> LLMSettings:
    """读取配置。已存在的环境变量优先于 .env 文件。"""
    if env_file is not None:
        load_dotenv(env_file, override=False)

    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise MissingApiKeyError("没有找到 DEEPSEEK_API_KEY，请在环境变量或 .env 中配置。")

    return LLMSettings(
        api_key=SecretStr(api_key),
        base_url=os.getenv("DEEPSEEK_BASE_URL", "").strip() or DEFAULT_BASE_URL,
        model=os.getenv("DEEPSEEK_MODEL", "").strip() or DEFAULT_MODEL,
    )
