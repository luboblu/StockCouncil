"""Agent 共用基底：呼叫 Claude 產出結構化輸出 + 記錄到 DB"""
from __future__ import annotations

from typing import Type, TypeVar

import anthropic
from pydantic import BaseModel

from stock_agents.db import database

T = TypeVar("T", bound=BaseModel)

_client: anthropic.Anthropic | None = None


def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def run_agent(
    *,
    agent_name: str,
    model: str,
    system: str,
    user_content: str,
    schema: Type[T],
    stock_id: str,
    max_tokens: int = 4096,
) -> T:
    """呼叫 LLM 產出符合 schema 的結構化報告，並寫入 agent_reports 表"""
    response = get_client().messages.parse(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user_content}],
        output_format=schema,
    )
    report: T = response.parsed_output
    database.save_agent_report(
        stock_id=stock_id,
        agent=agent_name,
        model=model,
        report=report.model_dump(),
    )
    return report
