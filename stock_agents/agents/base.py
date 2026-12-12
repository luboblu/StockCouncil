"""Agent 共用基底：呼叫 LLM 產出結構化輸出 + 記錄到 DB

LLM 後端（本機 Claude Code CLI 或 Anthropic API）由 stock_agents.llm 決定。
"""
from __future__ import annotations

from typing import Type, TypeVar

from pydantic import BaseModel

from stock_agents import llm
from stock_agents.db import database

T = TypeVar("T", bound=BaseModel)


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
    """呼叫 LLM 產出符合 schema 的結構化報告，並寫入 agent_reports 表

    失敗時丟 llm.LLMError。
    """
    backend = llm.get_backend()
    report: T = backend.parse(
        model=model,
        system=system,
        user_content=user_content,
        schema=schema,
        max_tokens=max_tokens,
    )
    database.save_agent_report(
        stock_id=stock_id,
        agent=agent_name,
        model=f"{backend.name}:{backend.effective_model(model)}",
        report=report.model_dump(),
    )
    return report
