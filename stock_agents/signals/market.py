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

DEFAULTS = {"enabled": True, "ma_days": 60, "max_stale_days": 3,
            # 大盤資料不能用（沒有、過期、空值或 0）時要不要暫停新的買點；持股警戒照常
            "pause_when_unavailable": False}


@dataclass
class MarketRegime:
    date: Optional[str]
    close: Optional[float]
    ma: Optional[float]
    ma_days: int
    bearish: Optional[bool]          # None = 無法判斷或沒有啟用
    reason: str
    enabled: bool = True             # False = 濾網沒有啟用，偏空大盤也照常列買點

    @property
    def label(self) -> str:
        if not self.enabled:
            return "濾網未啟用"
        if self.bearish is None:
            return "無法判斷"
        return "偏空" if self.bearish else "偏多"

    @property
    def status(self) -> str:
        """disabled（未啟用）／unavailable（資料不能用，未套用）／applied（已套用）"""
        if not self.enabled:
            return "disabled"
        return "unavailable" if self.bearish is None else "applied"


def market_config() -> dict:
    cfg = dict(DEFAULTS)
    cfg.update((CONFIG.get("signals") or {}).get("market_filter") or {})
    return cfg


def market_regime(index_df: Optional[pd.DataFrame], as_of, cfg: Optional[dict] = None) -> MarketRegime:
    """判斷 as_of 當天（含以前）的大盤狀態；index_df 需有 date、close"""
    c = market_config() if cfg is None else {**DEFAULTS, **cfg}
    n = int(c["ma_days"])
    as_of = pd.Timestamp(as_of)
    if not c.get("enabled", True):
        return MarketRegime(None, None, None, n, None, "大盤濾網沒有啟用，偏空大盤也照常列買點", enabled=False)
    if index_df is None or index_df.empty:
        return MarketRegime(None, None, None, n, None, "沒有大盤資料，未套用大盤濾網")

    df = index_df[["date", "close"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df[df["date"] <= as_of].sort_values("date")
    if len(df) < n:
        return MarketRegime(None, None, None, n, None, f"大盤資料不足 {n} 天，未套用大盤濾網")
    window = df["close"].tail(n)
    if window.isna().any() or (window <= 0).any():
        # NaN 比大小一律是 False、0 會被當成大跌，兩種都不能拿來判斷多空（dots 在 #16 的複查）
        return MarketRegime(str(df["date"].iloc[-1].date()), None, None, n, None,
                            f"近 {n} 天的大盤收盤有空值或 0，無法判斷，未套用大盤濾網")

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


def apply_market_filter(sig, regime: MarketRegime, pause_when_unavailable: bool = False):
    """大盤偏空時把偏多降為中性、拿掉買點；直接修改並回傳 sig"""
    if regime.status == "disabled":
        return sig
    if regime.bearish is None:
        sig.notes.append(regime.reason)
        if pause_when_unavailable and sig.stance == "bullish":
            sig.stance = "neutral"
            sig.buy_zone = None
            sig.no_buy_reasons.insert(0, f"大盤資料不能用（{regime.reason}），暫停新的買點")
        return sig
    if regime.bearish and sig.stance == "bullish":
        sig.stance = "neutral"
        sig.buy_zone = None
        sig.no_buy_reasons.insert(0, f"大盤偏空（{regime.reason}），偏多降為中性")
    return sig
