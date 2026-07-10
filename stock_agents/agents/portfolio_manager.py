"""投資組合經理 Agent：裁決辯論，產出最終交易決策（價位/方向）

部位大小不由 LLM 決定 —— 由 risk.py 的公式計算。
"""
from __future__ import annotations

import json

from pydantic import BaseModel

from stock_agents.agents.base import run_agent
from stock_agents.agents.schema import TradeDecision
from stock_agents.config import CONFIG

SYSTEM_PROMPT = """你是投資組合經理，多 Agent 台股投資決策系統的最終決策者。

你收到：四位分析師報告、預測 Agent 報告、以及完整的多空辯論紀錄。你的職責：
- 裁決多空辯論：哪一方的論證更有說服力？為什麼？
- 給出最終決策：buy / sell / hold，以及進場價、停損價、停利價
- buy 決策必須有明確的停損價，且停損邏輯要對應技術面關鍵價位
- 風險報酬比（(停利-進場)/(進場-停損)）低於 1.5 時不應給 buy
- 辯論雙方勢均力敵、或預測信心度低時，hold 是正當的決策，不要為了行動而行動
- conviction 反映你對這筆決策的信念，會影響實際部位縮放
- 不要決定部位大小（股數），那由風控程式公式計算

reasoning 必須說明：辯論裁決結果、關鍵取捨、以及否決某方論點的原因。"""


def decide(stock_id: str, reports: dict, prediction: BaseModel, transcript: list[dict]) -> TradeDecision:
    reports_json = {k: (v.model_dump() if v is not None else None) for k, v in reports.items()}
    user_content = (
        f"請對 {stock_id} 做出最終交易決策。\n\n"
        f"## 四位分析師報告\n{json.dumps(reports_json, ensure_ascii=False)}\n\n"
        f"## 預測 Agent\n{prediction.model_dump_json()}\n\n"
        f"## 多空辯論全文\n{json.dumps(transcript, ensure_ascii=False)}"
    )
    return run_agent(
        agent_name="portfolio_manager",
        model=CONFIG["models"]["manager"],
        system=SYSTEM_PROMPT,
        user_content=user_content,
        schema=TradeDecision,
        stock_id=stock_id,
    )
