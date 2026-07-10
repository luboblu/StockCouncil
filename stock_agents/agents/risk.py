"""風控 Agent（有否決權）—— 純程式規則，不靠 LLM

部位公式（計畫書指定）：
  單筆風險金額 = 總資金 × risk_per_trade
  部位股數     = 風險金額 ÷ (進場價 − 停損價)
  上限         = 總資金 × max_position_pct ÷ 進場價
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from stock_agents.agents.schema import TradeDecision
from stock_agents.config import CONFIG


@dataclass
class RiskCheckResult:
    verdict: str                # approved / reduced / vetoed / no_action
    shares: int = 0             # 核准股數（台股一張 = 1000 股）
    lots: float = 0.0           # 張數
    position_value: float = 0.0
    risk_amount: float = 0.0
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "shares": self.shares,
            "lots": self.lots,
            "position_value": self.position_value,
            "risk_amount": self.risk_amount,
            "reasons": self.reasons,
        }


def check(decision: TradeDecision) -> RiskCheckResult:
    cfg = CONFIG["risk"]
    capital = float(cfg["total_capital"])
    risk_amount = capital * float(cfg["risk_per_trade"])
    max_position_value = capital * float(cfg["max_position_pct"])

    if decision.action == "hold":
        return RiskCheckResult(verdict="no_action", reasons=["決策為觀望，無需部位計算"])

    if decision.action == "sell":
        return RiskCheckResult(verdict="approved", reasons=["賣出訊號：依現有持倉執行（本階段未串接持倉）"])

    # ---- buy 的硬性檢查 ----
    reasons: list[str] = []
    entry = decision.entry_price
    stop = decision.stop_loss
    tp = decision.take_profit

    if not entry or not stop:
        return RiskCheckResult(verdict="vetoed", reasons=["否決：buy 決策缺少進場價或停損價"])
    if stop >= entry:
        return RiskCheckResult(verdict="vetoed", reasons=[f"否決：停損價 {stop} 不低於進場價 {entry}"])

    per_share_risk = entry - stop
    risk_pct = per_share_risk / entry * 100
    if risk_pct > 15:
        return RiskCheckResult(
            verdict="vetoed",
            reasons=[f"否決：單股風險 {risk_pct:.1f}%（停損距離過遠），超過 15% 上限"],
        )

    if tp:
        rr = (tp - entry) / per_share_risk
        if rr < 1.5:
            return RiskCheckResult(
                verdict="vetoed",
                reasons=[f"否決：風險報酬比 {rr:.2f} 低於 1.5"],
            )
        reasons.append(f"風險報酬比 {rr:.2f} ≥ 1.5，通過")

    # ---- 部位公式 ----
    shares_by_risk = risk_amount / per_share_risk
    shares_by_cap = max_position_value / entry
    raw_shares = min(shares_by_risk, shares_by_cap)

    # conviction 縮放（0.5 以下砍半，滿信念全額）
    scale = max(0.5, decision.conviction)
    raw_shares *= scale

    # 台股整張 1000 股，向下取整；不足一張則以零股（100 股倍數）處理
    if raw_shares >= 1000:
        shares = int(raw_shares // 1000) * 1000
    else:
        shares = int(raw_shares // 100) * 100

    if shares <= 0:
        return RiskCheckResult(
            verdict="vetoed",
            reasons=["否決：依風險公式計算後部位不足最小交易單位"],
        )

    verdict = "approved"
    if shares_by_cap < shares_by_risk:
        verdict = "reduced"
        reasons.append(f"部位受單一持股上限 {cfg['max_position_pct']:.0%} 約束而縮減")
    reasons.append(
        f"風險金額 {risk_amount:,.0f} ÷ 單股風險 {per_share_risk:.1f} → "
        f"{shares:,} 股（conviction 縮放 {scale:.2f}）"
    )

    return RiskCheckResult(
        verdict=verdict,
        shares=shares,
        lots=round(shares / 1000, 2),
        position_value=round(shares * entry, 0),
        risk_amount=round(shares * per_share_risk, 0),
        reasons=reasons,
    )
