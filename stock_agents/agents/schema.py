"""所有 Agent 共用的輸出 Schema（Phase 2 驗收：格式穩定）

評分規約：score -100（極空）～ +100（極多），confidence 0～1。
"""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class AgentReport(BaseModel):
    """所有分析師共用的基底輸出格式"""
    score: int = Field(description="多空評分，-100（極度看空）到 100（極度看多）", ge=-100, le=100)
    confidence: float = Field(description="信心度 0~1", ge=0, le=1)
    summary: str = Field(description="一句話結論（繁體中文）")
    reasons: List[str] = Field(description="3~5 條具體理由，引用實際數字")


class TechnicalReport(AgentReport):
    """技術面分析師輸出"""
    trend: Literal["bullish", "bearish", "sideways"] = Field(description="趨勢判斷")
    entry_price: Optional[float] = Field(description="建議進場價位（觀望則 null）")
    stop_loss: Optional[float] = Field(description="停損價位")
    take_profit: Optional[float] = Field(description="停利目標價")
    timeframe: Literal["days", "weeks", "months"] = Field(description="建議持有時間框架")


class FundamentalReport(AgentReport):
    """基本面分析師輸出"""
    growth_outlook: Literal["accelerating", "stable", "decelerating"] = Field(description="營收/獲利成長動能")
    valuation_view: Literal["cheap", "fair", "expensive"] = Field(description="目前估值水位判斷")


class ChipsReport(AgentReport):
    """籌碼面分析師輸出"""
    smart_money_flow: Literal["inflow", "outflow", "neutral"] = Field(description="法人資金流向判斷")


class SentimentReport(AgentReport):
    """新聞情緒分析師輸出"""
    key_events: List[str] = Field(description="影響股價的重大事件摘要（無則空陣列）")


class PredictionReport(BaseModel):
    """預測 Agent：綜合四位分析師報告"""
    direction: Literal["up", "down", "flat"] = Field(description="預期方向")
    expected_move_pct: float = Field(
        description="預期漲跌幅（%），區間中值；符號須與 direction 一致（down 為負、up 為正、flat 接近 0）"
    )
    confidence: float = Field(description="信心度 0~1", ge=0, le=1)
    timeframe: Literal["days", "weeks", "months"] = Field(description="預測時間框架")
    rationale: str = Field(description="綜合判斷理由，說明如何權衡四位分析師的分歧")


class DebateArgument(BaseModel):
    """多空辯論單方論點"""
    points: List[str] = Field(description="3~5 條論點，須引用分析師報告中的具體數字")
    rebuttal: str = Field(description="對對方前一輪論點的反駁（第一輪填寫對整體共識的挑戰）")


class TradeDecision(BaseModel):
    """投資組合經理最終決策（部位大小由程式公式計算，不在此）"""
    action: Literal["buy", "sell", "hold"] = Field(description="買進/賣出/觀望")
    entry_price: Optional[float] = Field(description="限價進場價位（hold 則 null）")
    stop_loss: Optional[float] = Field(description="停損價（buy 必填）")
    take_profit: Optional[float] = Field(description="停利目標價")
    conviction: float = Field(description="決策信念 0~1，影響部位縮放", ge=0, le=1)
    reasoning: str = Field(description="決策理由：如何權衡預測、辯論結論與風險")
