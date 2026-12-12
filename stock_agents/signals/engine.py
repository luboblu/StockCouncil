"""訊號引擎：把技術指標轉成新手看得懂的狀態與參考價位

設計原則（docs/IMPROVEMENT_PLAN.md 4.1）：
- 數字全部由程式算，同一份資料每次結果相同；LLM 只負責之後寫白話說明
- 狀態由幾條簡單規則加總打分，每條規則都附一句白話理由
- 只有「偏多」且長期趨勢沒有轉空時才給參考買進區間（下跌趨勢不接刀）
- 只用決策日（含）以前的資料，可直接拿去回測

規則（每條 +1 或 −1，法人那條資料不足時為 0）：
  1. 收盤在 20 日線之上／之下（短期）
  2. 20 日線在 60 日線之上／之下（中期排列）
  3. 收盤在 60 日線之上／之下（長期）
  4. MACD 柱狀體為正／負（動能）
  5. 20 日線比 slope_days 天前高／低（短期方向）
  6. 三大法人近 chips_days 日合計買超／賣超（有資料才算）
總分 ≥ bullish_score 為偏多，≤ bearish_score 為偏空，其餘中性。

長期趨勢轉空 = 收盤在 60 日線之下，且 60 日線比 long_slope_days 天前低。

價位（ATR = 近 14 日平均每日真實波動）：
  支撐       = 20 日線（收盤在 20 日線之上時），否則近 20 日最低價
  買進區間   = 支撐 ± buy_band_atr × ATR，且上緣不高於收盤（拉回才買、不追高）
  停損       = 買進區間下緣 − stop_buffer_atr × ATR
  賣出區間   = max(近 20 日最高價, 買進區間上緣 + target_atr × ATR) 起算，寬 sell_band_atr × ATR
  若（賣出區間下緣 − 買進中價）÷（買進中價 − 停損）< min_reward_risk，不給買進區間
停損與賣出區間對所有狀態都會算，給已經持有的人參考。
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Optional

import pandas as pd

from stock_agents.config import CONFIG

DEFAULTS = {
    "bullish_score": 3,
    "bearish_score": -3,
    "buy_band_atr": 0.5,
    "stop_buffer_atr": 1.0,
    "target_atr": 2.0,
    "sell_band_atr": 0.5,
    "min_reward_risk": 1.5,
    "slope_days": 5,
    "long_slope_days": 20,
    "chips_days": 5,
}

STANCE_LABELS = {
    "bullish": "偏多",
    "neutral": "中性",
    "bearish": "偏空",
    "insufficient": "資料不足",
}


@dataclass
class Rule:
    name: str
    points: int
    reason: str


@dataclass
class Signal:
    stock_id: str
    date: str
    close: float
    stance: str                                  # bullish / neutral / bearish / insufficient
    score: int = 0
    rules: list[Rule] = field(default_factory=list)
    long_term_bearish: bool = False
    atr: Optional[float] = None
    support: Optional[float] = None
    buy_zone: Optional[tuple[float, float]] = None
    sell_zone: Optional[tuple[float, float]] = None
    stop_loss: Optional[float] = None
    notes: list[str] = field(default_factory=list)

    @property
    def stance_label(self) -> str:
        return STANCE_LABELS[self.stance]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["stance_label"] = self.stance_label
        return d


def signal_config() -> dict:
    cfg = dict(DEFAULTS)
    cfg.update(CONFIG.get("signals") or {})
    return cfg


# ---------------------------------------------------------------- 價格跳動單位

def tick_size(price: float) -> float:
    """台股上市櫃股票升降單位"""
    if price < 10:
        return 0.01
    if price < 50:
        return 0.05
    if price < 100:
        return 0.1
    if price < 500:
        return 0.5
    if price < 1000:
        return 1.0
    return 5.0


def round_to_tick(price: float, mode: str = "nearest") -> float:
    """把價格對齊到台股可掛單的價位；mode = nearest / down / up"""
    tick = tick_size(price)
    steps = price / tick
    if mode == "down":
        n = math.floor(steps + 1e-9)
    elif mode == "up":
        n = math.ceil(steps - 1e-9)
    else:
        n = math.floor(steps + 0.5)
    decimals = 2 if tick < 0.1 else 1
    return round(n * tick, decimals)


# ---------------------------------------------------------------- 法人

def institutional_net(chips_df: Optional[pd.DataFrame], as_of: pd.Timestamp, days: int) -> Optional[float]:
    """三大法人近 days 個交易日（as_of 當天含以前）買賣超合計（股）；無資料回傳 None

    chips_df 為 FinMind TaiwanStockInstitutionalInvestorsBuySell 格式（date, name, buy, sell）。
    """
    if chips_df is None or chips_df.empty:
        return None
    df = chips_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] <= as_of]
    if df.empty:
        return None
    daily = (df["buy"] - df["sell"]).groupby(df["date"]).sum().sort_index()
    recent = daily.tail(days)
    if len(recent) < days:
        return None
    return float(recent.sum())


# ---------------------------------------------------------------- 主函式

def compute_signal(
    stock_id: str,
    ind_df: pd.DataFrame,
    chips_df: Optional[pd.DataFrame] = None,
    cfg: Optional[dict] = None,
) -> Signal:
    """依最後一天（含）以前的資料產出訊號

    ind_df：compute_indicators 的輸出（需含 ma20、ma60、macd_hist、atr14）。
    """
    c = signal_config() if cfg is None else {**DEFAULTS, **cfg}
    df = ind_df.reset_index(drop=True)
    last = df.iloc[-1]
    as_of = pd.Timestamp(last["date"])
    close = float(last["close"])
    sig = Signal(stock_id=stock_id, date=str(as_of.date()), close=close, stance="insufficient")

    need = max(int(c["slope_days"]), int(c["long_slope_days"]))
    required = ["ma20", "ma60", "macd_hist", "atr14"]
    if len(df) <= need or any(pd.isna(last[col]) for col in required) or pd.isna(df["ma60"].iloc[-1 - need]):
        sig.notes.append("歷史資料不足（至少需要約 80 個交易日），暫不判斷")
        return sig

    ma20, ma60 = float(last["ma20"]), float(last["ma60"])
    atr = float(last["atr14"])
    ma20_past = float(df["ma20"].iloc[-1 - int(c["slope_days"])])
    ma60_past = float(df["ma60"].iloc[-1 - int(c["long_slope_days"])])
    sig.atr = round(atr, 2)

    # ---- 打分 ----
    rules = [
        Rule("close_vs_ma20", 1 if close > ma20 else -1,
             f"收盤 {close:g} {'站上' if close > ma20 else '跌破'} 20 日均線 {ma20:g}"),
        Rule("ma20_vs_ma60", 1 if ma20 > ma60 else -1,
             f"20 日均線 {ma20:g} {'高於' if ma20 > ma60 else '低於'} 60 日均線 {ma60:g}"),
        Rule("close_vs_ma60", 1 if close > ma60 else -1,
             f"收盤在 60 日均線{'之上，長期趨勢向上' if close > ma60 else '之下，長期趨勢偏弱'}"),
        Rule("macd_hist", 1 if last["macd_hist"] > 0 else -1,
             f"MACD 動能{'轉強' if last['macd_hist'] > 0 else '轉弱'}"),
        Rule("ma20_slope", 1 if ma20 > ma20_past else -1,
             f"20 日均線{'往上' if ma20 > ma20_past else '往下'}"),
    ]
    net = institutional_net(chips_df, as_of, int(c["chips_days"]))
    if net is not None and net != 0:
        lots = abs(net) / 1000
        rules.append(Rule("institutional", 1 if net > 0 else -1,
                          f"三大法人近 {c['chips_days']} 日合計{'買超' if net > 0 else '賣超'} {lots:,.0f} 張"))
    else:
        rules.append(Rule("institutional", 0, "法人資料不足或買賣持平，不計分"))

    sig.rules = rules
    sig.score = sum(r.points for r in rules)
    if sig.score >= c["bullish_score"]:
        sig.stance = "bullish"
    elif sig.score <= c["bearish_score"]:
        sig.stance = "bearish"
    else:
        sig.stance = "neutral"

    sig.long_term_bearish = close < ma60 and ma60 < ma60_past

    # ---- 價位 ----
    support = ma20 if close >= ma20 else float(df["min"].tail(20).min())
    sig.support = round_to_tick(support)
    band = c["buy_band_atr"] * atr
    buy_low = support - band
    buy_high = min(support + band, close)
    stop = buy_low - c["stop_buffer_atr"] * atr
    sell_low = max(float(df["max"].tail(20).max()), buy_high + c["target_atr"] * atr)
    sell_high = sell_low + c["sell_band_atr"] * atr

    sig.stop_loss = round_to_tick(stop, "down") if stop > 0 else None
    sig.sell_zone = (round_to_tick(sell_low, "up"), round_to_tick(sell_high, "up"))

    if sig.stance != "bullish":
        sig.notes.append("狀態不是偏多，不給買進區間")
    elif sig.long_term_bearish:
        sig.notes.append("長期趨勢轉空（跌破 60 日線且 60 日線往下），不給買進區間，避免越跌越買")
    elif buy_low <= 0 or buy_low >= buy_high:
        sig.notes.append("支撐離收盤太遠或太近，找不到合理的拉回買點")
    else:
        mid = (buy_low + buy_high) / 2
        rr = (sell_low - mid) / (mid - stop)
        if rr < c["min_reward_risk"]:
            sig.notes.append(f"報酬風險比 {rr:.1f} 低於 {c['min_reward_risk']}，不給買進區間")
        else:
            sig.buy_zone = (round_to_tick(buy_low, "up"), round_to_tick(buy_high, "down"))
            if sig.buy_zone[0] > sig.buy_zone[1]:
                sig.buy_zone = None
                sig.notes.append("區間太窄，對齊價位後沒有空間")
    return sig


# ---------------------------------------------------------------- 文字輸出

def _zone(z: Optional[tuple[float, float]]) -> str:
    return f"{z[0]:g}–{z[1]:g}" if z else "—"


def format_signal_text(sig: Signal, name: str = "") -> str:
    """把訊號排成新手看得懂的純文字卡片（每日報告 C1 會再加上白話說明）"""
    title = f"{sig.stock_id} {name}".strip()
    lines = [f"{title}｜{sig.date} 收盤 {sig.close:g}｜{sig.stance_label}（{sig.score:+d} 分）"]
    if sig.stance == "insufficient":
        lines += [f"・{n}" for n in sig.notes]
        return "\n".join(lines)
    if sig.buy_zone:
        lines.append(f"・參考買進區間：{_zone(sig.buy_zone)}（拉回才買，不追高）")
    lines.append(f"・參考賣出區間：{_zone(sig.sell_zone)}")
    if sig.stop_loss is not None:
        lines.append(f"・停損：{sig.stop_loss:g}（跌破就認錯）")
    lines.append("・依據：")
    lines += [f"    {'+' if r.points > 0 else '−' if r.points < 0 else '·'} {r.reason}" for r in sig.rules]
    lines += [f"・{n}" for n in sig.notes]
    return "\n".join(lines)
