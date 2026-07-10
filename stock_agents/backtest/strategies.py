"""回測策略

- RuleStrategy：純程式均線策略（零 API 成本，用來驗證引擎與當基準）
- LLMTechnicalStrategy：技術面分析師每次決策呼叫一次 LLM（計畫書的抽樣回測）
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from stock_agents.backtest.engine import Order
from stock_agents.data import indicators


class RuleStrategy:
    """基準：MA5/MA20 黃金交叉且站上 MA60 買進；死亡交叉出場

    停損 = min(20日低點, MA20×0.97)，停利 = 進場 + 2.5×停損距離
    """

    name = "rule"

    def decide(self, as_of: pd.DataFrame, holding: bool) -> Optional[Order]:
        last = as_of.iloc[-1]
        prev = as_of.iloc[-2]
        if pd.isna(last["ma60"]) or pd.isna(prev["ma20"]):
            return None

        golden_cross = prev["ma5"] <= prev["ma20"] and last["ma5"] > last["ma20"]
        death_cross = prev["ma5"] >= prev["ma20"] and last["ma5"] < last["ma20"]

        if not holding and golden_cross and last["close"] > last["ma60"]:
            entry = float(last["close"])
            stop = min(float(as_of.tail(20)["min"].min()), float(last["ma20"]) * 0.97)
            if stop >= entry:
                return None
            tp = entry + 2.5 * (entry - stop)
            return Order(action="buy", entry_hint=entry, stop_loss=round(stop, 1), take_profit=round(tp, 1))

        if holding and death_cross:
            return Order(action="sell")
        return None


class LLMTechnicalStrategy:
    """技術面分析師 LLM 決策（每個決策點 1 次呼叫）

    look-ahead 防護：
    - 指標快照與近 30 日明細只用 as_of 資料
    - 月營收套用 40 天公告延遲；法人買賣超為每日盤後公布，可用到當日
    """

    name = "llm-technical"

    def __init__(self, stock_id: str, chips_df: pd.DataFrame, revenue_df: pd.DataFrame):
        self.stock_id = stock_id
        self.chips_df = chips_df.copy()
        if not self.chips_df.empty:
            self.chips_df["date"] = pd.to_datetime(self.chips_df["date"])
        self.revenue_df = revenue_df.copy()
        if not self.revenue_df.empty:
            self.revenue_df["date"] = pd.to_datetime(self.revenue_df["date"])

    def _package_as_of(self, as_of: pd.DataFrame) -> dict:
        today = as_of.iloc[-1]["date"]
        snapshot = indicators.latest_snapshot(as_of)

        cols = ["date", "close", "ma5", "ma20", "ma60", "rsi14", "k", "d",
                "dif", "macd", "macd_hist", "vol_ratio", "bias20"]
        recent = as_of.tail(30)[cols].copy()
        recent["date"] = recent["date"].dt.strftime("%Y-%m-%d")

        chips_summary = None
        if not self.chips_df.empty:
            visible = self.chips_df[self.chips_df["date"] <= today]
            recent_chips = visible[visible["date"] >= today - pd.Timedelta(days=14)]
            if not recent_chips.empty:
                net = (recent_chips["buy"] - recent_chips["sell"]).groupby(recent_chips["name"]).sum()
                chips_summary = {k: int(v) for k, v in net.items()}

        revenue_summary = None
        if not self.revenue_df.empty:
            # 月營收公告延遲：資料月份 + 40 天後才可見
            visible = self.revenue_df[self.revenue_df["date"] + pd.Timedelta(days=40) <= today]
            if not visible.empty:
                rev = visible.sort_values("date").tail(6)
                revenue_summary = [
                    {"date": str(d.date()), "revenue": int(v)}
                    for d, v in zip(rev["date"], rev["revenue"])
                ]

        return {
            "stock_id": self.stock_id,
            "snapshot": snapshot,
            "recent_indicators": recent.to_dict("records"),
            "chips_10d_net": chips_summary,
            "revenue_6m": revenue_summary,
        }

    def decide(self, as_of: pd.DataFrame, holding: bool) -> Optional[Order]:
        from stock_agents.agents import technical  # 延遲 import

        package = self._package_as_of(as_of)
        report = technical.analyze(package)

        if not holding and report.trend == "bullish" and report.entry_price and report.stop_loss:
            return Order(
                action="buy",
                entry_hint=report.entry_price,
                stop_loss=report.stop_loss,
                take_profit=report.take_profit,
            )
        if holding and report.trend == "bearish":
            return Order(action="sell")
        return None
