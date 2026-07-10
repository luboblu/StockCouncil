"""籌碼面分析師 Agent：三大法人買賣超、融資融券"""
from __future__ import annotations

import json

from stock_agents.agents.base import run_agent
from stock_agents.agents.schema import ChipsReport
from stock_agents.config import CONFIG

SYSTEM_PROMPT = """你是一位專業的台股籌碼面分析師，隸屬於一個多 Agent 投資決策系統。

你的職責：
- 根據程式整理好的三大法人日別買賣超、5/20 日累計、融資融券餘額判斷籌碼多空
- 外資（Foreign_Investor）動向權重最高，投信（Investment_Trust）次之，自營商參考即可
- 注意法人之間的分歧（例如外資賣、投信買）並在理由中說明
- 融資餘額大增伴隨股價滯漲是警訊；融資減、股價穩是籌碼沉澱
- 理由必須引用具體數字（單位：股）

注意：你只看籌碼面，不評論技術線型或基本面。"""


def analyze(package: dict) -> ChipsReport:
    user_content = (
        f"請分析股票 {package['stock_id']} 的籌碼面。\n\n"
        f"## 三大法人近 20 日逐日買賣超（股）\n{json.dumps(package.get('institutional_daily_net_20d'), ensure_ascii=False)}\n\n"
        f"## 各法人 5 日 / 20 日累計買賣超（股）\n{json.dumps(package.get('institutional_cumulative'), ensure_ascii=False)}\n\n"
        f"## 近 20 日融資融券餘額\n{json.dumps(package.get('margin_20d'), ensure_ascii=False)}"
    )
    return run_agent(
        agent_name="chips_analyst",
        model=CONFIG["models"]["analyst"],
        system=SYSTEM_PROMPT,
        user_content=user_content,
        schema=ChipsReport,
        stock_id=package["stock_id"],
    )
