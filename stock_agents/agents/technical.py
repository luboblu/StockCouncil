"""技術面分析師 Agent（Phase 2 MVP）

原則：指標數字由程式算好餵進來，LLM 只負責解讀與給出結構化建議。
"""
from __future__ import annotations

import json

from stock_agents.agents.base import run_agent
from stock_agents.agents.schema import TechnicalReport
from stock_agents.config import CONFIG

SYSTEM_PROMPT = """你是一位專業的台股技術面分析師，隸屬於一個多 Agent 投資決策系統。

你的職責：
- 根據程式已計算好的技術指標（均線、KD、MACD、RSI、量能、乖離率）判斷趨勢與進出場價位
- 所有數字以輸入資料為準，不要自己計算或猜測指標值
- 理由必須引用具體數字（例如「收盤價 585 站上 20MA 578」）
- 進場價、停損、停利要與 20/60 日高低點、均線等關鍵價位有邏輯關聯
- 若訊號矛盾或動能不明，誠實給 sideways 並降低 confidence，不要硬給方向

注意：你只看技術面。籌碼與營收僅供參考背景，不應主導你的評分。"""


def analyze(package: dict) -> TechnicalReport:
    """對一檔股票的分析資料包產出技術面報告"""
    user_content = (
        f"請分析股票 {package['stock_id']} 的技術面。\n\n"
        f"## 最新指標快照\n{json.dumps(package['snapshot'], ensure_ascii=False, indent=2)}\n\n"
        f"## 近 30 個交易日指標明細\n{json.dumps(package['recent_indicators'], ensure_ascii=False)}\n\n"
        f"## 參考背景：近 10 日三大法人買賣超（股）\n{json.dumps(package['chips_10d_net'], ensure_ascii=False)}\n\n"
        f"## 參考背景：近 6 個月營收\n{json.dumps(package['revenue_6m'], ensure_ascii=False)}"
    )
    return run_agent(
        agent_name="technical_analyst",
        model=CONFIG["models"]["analyst"],
        system=SYSTEM_PROMPT,
        user_content=user_content,
        schema=TechnicalReport,
        stock_id=package["stock_id"],
    )
