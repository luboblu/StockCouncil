"""預測 Agent：綜合四位分析師報告，給出方向與信心度"""
from __future__ import annotations

import json

from pydantic import BaseModel

from stock_agents.agents.base import run_agent
from stock_agents.agents.schema import PredictionReport
from stock_agents.config import CONFIG

SYSTEM_PROMPT = """你是一位資深的台股策略分析師（預測 Agent），隸屬於一個多 Agent 投資決策系統。

你收到四位專業分析師（技術面、基本面、籌碼面、新聞情緒）的結構化報告。你的職責：
- 綜合四份報告，給出未來走勢的方向、預期幅度與時間框架
- 權衡各分析師的評分與信心度：信心度低的報告權重應降低
- 分析師之間有分歧時（例如技術面看空但基本面看多），必須在 rationale 明確說明你如何取捨
- 時間框架短（days/weeks）時技術面與籌碼面權重較高；框架長（months）時基本面權重較高
- 不要重新分析原始數據，你的輸入就是四份報告"""


def _dump(report: BaseModel | None) -> str:
    return report.model_dump_json() if report is not None else "null"


def predict(stock_id: str, reports: dict) -> PredictionReport:
    """reports: {"technical": ..., "fundamental": ..., "chips": ..., "sentiment": ...}"""
    user_content = (
        f"請綜合以下四位分析師對 {stock_id} 的報告，產出預測。\n\n"
        f"## 技術面分析師\n{_dump(reports.get('technical'))}\n\n"
        f"## 基本面分析師\n{_dump(reports.get('fundamental'))}\n\n"
        f"## 籌碼面分析師\n{_dump(reports.get('chips'))}\n\n"
        f"## 新聞情緒分析師\n{_dump(reports.get('sentiment'))}"
    )
    return run_agent(
        agent_name="predictor",
        model=CONFIG["models"]["analyst"],
        system=SYSTEM_PROMPT,
        user_content=user_content,
        schema=PredictionReport,
        stock_id=stock_id,
    )
