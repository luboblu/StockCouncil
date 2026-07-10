"""多空辯論（Bull vs Bear）：兩個 agent 互相攻防，降低單一視角偏誤

流程：多方立論 → 空方立論+反駁 → 多方反駁 → 空方反駁（回合數可在 config 調整）。
辯論全文交給投資組合經理做最終裁決。
"""
from __future__ import annotations

from pydantic import BaseModel

from stock_agents.agents.base import run_agent
from stock_agents.agents.schema import DebateArgument
from stock_agents.config import CONFIG

BULL_SYSTEM = """你是多空辯論中的「多方辯手」（Bull），隸屬於一個多 Agent 台股投資決策系統。

你的職責：
- 從分析師報告與預測中找出最有力的「買進理由」
- 針對空方的論點逐一反駁，指出其論據的弱點或被忽略的正面訊號
- 論點必須引用報告中的具體數字，不可捏造
- 你是辯手不是啦啦隊：如果多方論據真的很弱，承認弱點但把論證聚焦在風險報酬比"""

BEAR_SYSTEM = """你是多空辯論中的「空方辯手」（Bear），隸屬於一個多 Agent 台股投資決策系統。

你的職責：
- 從分析師報告與預測中找出所有「風險與看空理由」
- 針對多方的論點逐一反駁，指出過度樂觀的假設或被忽略的警訊
- 論點必須引用報告中的具體數字，不可捏造
- 你是辯手不是唱衰者：如果空方論據真的很弱，承認弱點但強調下檔風險與不確定性"""


def _context(stock_id: str, reports: dict, prediction: BaseModel) -> str:
    parts = [f"標的：{stock_id}\n"]
    for name, rep in reports.items():
        if rep is not None:
            parts.append(f"## {name} 分析師報告\n{rep.model_dump_json()}\n")
    parts.append(f"## 預測 Agent 報告\n{prediction.model_dump_json()}\n")
    return "\n".join(parts)


def run_debate(stock_id: str, reports: dict, prediction: BaseModel, rounds: int | None = None) -> list[dict]:
    """執行多空辯論，回傳逐輪紀錄（供經理裁決與 DB 追溯）"""
    rounds = rounds or CONFIG.get("debate", {}).get("rounds", 2)
    model = CONFIG["models"]["analyst"]
    context = _context(stock_id, reports, prediction)

    transcript: list[dict] = []

    def transcript_text() -> str:
        if not transcript:
            return "（目前還沒有任何發言，你是第一位發言者）"
        return "\n\n".join(
            f"[第{t['round']}輪 {t['side']}]\n論點: {t['points']}\n反駁: {t['rebuttal']}"
            for t in transcript
        )

    for r in range(1, rounds + 1):
        for side, system in (("bull", BULL_SYSTEM), ("bear", BEAR_SYSTEM)):
            user_content = (
                f"{context}\n"
                f"## 辯論紀錄（目前第 {r} 輪，你代表 {'多方' if side == 'bull' else '空方'}）\n"
                f"{transcript_text()}\n\n"
                f"請提出你這一輪的論點與反駁。"
            )
            arg = run_agent(
                agent_name=f"debate_{side}",
                model=model,
                system=system,
                user_content=user_content,
                schema=DebateArgument,
                stock_id=stock_id,
            )
            transcript.append({
                "round": r,
                "side": side,
                "points": arg.points,
                "rebuttal": arg.rebuttal,
            })
    return transcript
