"""基本面分析師 Agent：月營收、EPS、估值（PER/PBR/殖利率）"""
from __future__ import annotations

import json

from stock_agents.agents.base import run_agent
from stock_agents.agents.schema import FundamentalReport
from stock_agents.config import CONFIG

SYSTEM_PROMPT = """你是一位專業的台股基本面分析師，隸屬於一個多 Agent 投資決策系統。

你的職責：
- 根據程式已計算好的月營收 YoY/MoM、近 8 季 EPS、PER/PBR/殖利率評估公司體質與估值
- 所有數字以輸入資料為準，不要引用資料外的財務數據或自行推算
- 理由必須引用具體數字（例如「近月營收 YoY +32%，連續 4 個月加速」）
- 估值判斷要對照 60 日 PER 區間，說明目前落在區間何處
- 資料不足以判斷時，降低 confidence 並在 summary 說明缺口

注意：你只看基本面，不評論技術線型或籌碼。"""


def analyze(package: dict) -> FundamentalReport:
    user_content = (
        f"請分析股票 {package['stock_id']} 的基本面。\n\n"
        f"## 近 12 個月營收（含 MoM/YoY %）\n{json.dumps(package.get('revenue_12m'), ensure_ascii=False)}\n\n"
        f"## 近 8 季 EPS\n{json.dumps(package.get('eps_8q'), ensure_ascii=False)}\n\n"
        f"## 估值（最新 + 60 日 PER 區間）\n{json.dumps(package.get('valuation'), ensure_ascii=False)}"
    )
    return run_agent(
        agent_name="fundamental_analyst",
        model=CONFIG["models"]["analyst"],
        system=SYSTEM_PROMPT,
        user_content=user_content,
        schema=FundamentalReport,
        stock_id=package["stock_id"],
    )
