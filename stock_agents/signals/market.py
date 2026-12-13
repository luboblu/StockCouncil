"""大盤狀態濾網（計畫 §4.6）

加權指數收盤在 N 日均線之下時，個股的「偏多」降為「中性」並不列買點，報告註明原因。
只用決策日（含）以前的大盤資料；沒有大盤資料時不套用，並在訊號備註說明。

資料：FinMind TaiwanStockTotalReturnIndex（加權報酬指數，含息，免費層可用）。
含息指數比價格指數略高，對 60 日線判斷影響很小。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from stock_agents.config import CONFIG

DEFAULTS = {"enabled": True, "ma_days": 60, "max_stale_days": 3}


@dataclass
class MarketRegime:
    date: Optional[str]
    close: Optional[float]
    ma: Optional[float]
    ma_days: int
    bearish: Optional[bool]          # None = 無法判斷
    reason: str

    @property
    def label(self) -> str:
        if self.bearish is None:
            return "無法判斷"
        return "偏空" if self.bearish else "偏多"


def market_config() -> dict:
    cfg = dict(DEFAULTS)
    cfg.update((CONFIG.get("signals") or {}).get("market_filter") or {})
    return cfg


def market_regime(index_df: Optional[pd.DataFrame], as_of, cfg: Optional[dict] = None) -> MarketRegime:
    """判斷 as_of 當天（含以前）的大盤狀態；index_df 需有 date、close"""
    c = market_config() if cfg is None else {**DEFAULTS, **cfg}
    n = int(c["ma_days"])
    as_of = pd.Timestamp(as_of)
    if index_df is None or index_df.empty:
        return MarketRegime(None, None, None, n, None, "沒有大盤資料，未套用大盤濾網")

    df = index_df[["date", "close"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] <= as_of].sort_values("date")
    if len(df) < n:
        return MarketRegime(None, None, None, n, None, f"大盤資料不足 {n} 天，未套用大盤濾網")

    last = df.iloc[-1]
    from stock_agents.trading_calendar import stale_text

    lag, _ = stale_text(last["date"], as_of)
    if lag > int(c["max_stale_days"]):
        return MarketRegime(str(last["date"].date()), None, None, n, None,
                            f"大盤資料停在 {last['date'].date()}，未套用大盤濾網")

    close = float(last["close"])
    ma = float(df["close"].tail(n).mean())
    bearish = close < ma
    reason = (f"加權指數 {close:,.0f} {'低於' if bearish else '高於'} {n} 日均線 {ma:,.0f}")
    return MarketRegime(str(last["date"].date()), round(close, 2), round(ma, 2), n, bearish, reason)


def apply_market_filter(sig, regime: MarketRegime):
    """大盤偏空時把偏多降為中性、拿掉買點；直接修改並回傳 sig"""
    if regime.bearish is None:
        sig.notes.append(regime.reason)
        return sig
    if regime.bearish and sig.stance == "bullish":
        sig.stance = "neutral"
        sig.buy_zone = None
        sig.no_buy_reasons.insert(0, f"大盤偏空（{regime.reason}），偏多降為中性")
    return sig
