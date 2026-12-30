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
停損與賣出區間對所有狀態都會算，給已經持有的人參考。

「方向」和「有沒有可執行的買點」分開：偏多不等於有買點。以下任一條成立就不列買點，
並把原因寫進 no_buy_reasons：
  - 狀態不是偏多、長期趨勢轉空
  - 資料過期（最後一筆比 today 晚超過 max_stale_days 個交易日，可能停牌或沒更新）
  - 太冷門（近 20 日平均成交量低於 min_avg_volume_lots 張）
  - 價位關係不成立：必須 停損 < 買進下緣 ≤ 買進上緣 < 賣出下緣
  - 以買進上緣成交、扣掉手續費與證交稅後，報酬風險比低於 min_reward_risk
訊號只對下一個交易日有效（valid_until，依證交所休市日曆；沒有日曆就留空）；開盤要落在買進區間內才買；停損是收盤確認（STOP_RULE）。
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Optional

import pandas as pd

from stock_agents import trading_calendar
from stock_agents.config import CONFIG

FEE_RATE = 0.001425   # 手續費（買賣各一次）
TAX_RATE = 0.003      # 證交稅（賣出）

DEFAULTS = {
    "bullish_score": 3,
    "bearish_score": -3,
    "buy_band_atr": 0.5,
    "stop_buffer_atr": 1.0,
    "target_atr": 4.0,
    "sell_band_atr": 0.5,
    "min_reward_risk": 1.5,
    "slope_days": 5,
    "long_slope_days": 20,
    "chips_days": 5,
    "max_stale_days": 3,
    "min_avg_volume_lots": 500,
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
    avg_volume_lots: Optional[float] = None      # 近 20 日平均成交（張）
    reward_risk: Optional[float] = None          # 以買進上緣、按比例費率估算（未含最低手續費），顯示用兩位小數
    valid_until: Optional[str] = None            # 訊號只對這個交易日有效
    no_buy_reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def stance_label(self) -> str:
        return STANCE_LABELS[self.stance]

    @property
    def has_buy_point(self) -> bool:
        return self.buy_zone is not None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["stance_label"] = self.stance_label
        return d


def signal_config() -> dict:
    cfg = dict(DEFAULTS)
    cfg.update(CONFIG.get("signals") or {})
    return cfg


# ---------------------------------------------------------------- 價格跳動單位

def tick_size(price: float, etf: bool = False) -> float:
    """台股升降單位；ETF（含受益憑證）50 元以下 0.01、以上 0.05"""
    if etf:
        return 0.01 if price < 50 else 0.05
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


def round_to_tick(price: float, mode: str = "nearest", etf: bool = False) -> float:
    """把價格對齊到台股可掛單的價位；mode = nearest / down / up"""
    tick = tick_size(price, etf)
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


def reward_risk_ok(raw: Optional[float], threshold: float) -> bool:
    """用原始值判斷門檻：1.496 不通過、1.500 通過（不能先四捨五入再比）"""
    return raw is not None and raw >= threshold


# ---------------------------------------------------------------- 主函式

def compute_signal(
    stock_id: str,
    ind_df: pd.DataFrame,
    chips_df: Optional[pd.DataFrame] = None,
    cfg: Optional[dict] = None,
    today: Optional[str | pd.Timestamp] = None,
    market_df: Optional[pd.DataFrame] = None,
    etf: bool = False,
) -> Signal:
    """依最後一天（含）以前的資料產出訊號

    ind_df：compute_indicators 的輸出（需含 ma20、ma60、macd_hist、atr14、vol_ma20）。
    today：產報當天（用來判斷資料是否過期）；None 表示不檢查（回測用）。
    etf：是否為 ETF（升降單位不同）。
    market_df：加權指數（date、close）；給了且 signals.market_filter.enabled 為真時套用大盤濾網。
    """
    c = signal_config() if cfg is None else {**DEFAULTS, **cfg}
    df = ind_df.reset_index(drop=True)
    last = df.iloc[-1]
    as_of = pd.Timestamp(last["date"])
    close = float(last["close"])
    sig = Signal(stock_id=stock_id, date=str(as_of.date()), close=close, stance="insufficient")
    # 下一個交易日（交易所日曆）；沒有那一年的休市日曆就留空，報告寫「有效日未確認」
    nxt = trading_calendar.next_trading_day(as_of)
    sig.valid_until = str(nxt) if nxt else None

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
    if not pd.isna(last.get("vol_ma20")):
        sig.avg_volume_lots = round(float(last["vol_ma20"]) / 1000, 1)

    def tick(price: float, mode: str = "nearest") -> float:
        return round_to_tick(price, mode, etf)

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
    sig.support = tick(support)
    band = c["buy_band_atr"] * atr
    buy_low = support - band
    buy_high = min(support + band, close)
    stop = buy_low - c["stop_buffer_atr"] * atr
    sell_low = max(float(df["max"].tail(20).max()), buy_high + c["target_atr"] * atr)
    sell_high = sell_low + c["sell_band_atr"] * atr

    sig.stop_loss = tick(stop, "down") if stop > 0 else None
    sig.sell_zone = (tick(sell_low, "up"), tick(sell_high, "up"))

    # ---- 有沒有可執行的買點 ----
    reasons = sig.no_buy_reasons
    if sig.stance != "bullish":
        reasons.append(f"狀態是{sig.stance_label}，不是偏多")
    if sig.long_term_bearish:
        reasons.append("長期趨勢轉空（跌破 60 日線且 60 日線往下），避免越跌越買")
    if today is not None:
        lag, unit = trading_calendar.stale_text(as_of, pd.Timestamp(today))
        if lag > int(c["max_stale_days"]):
            reasons.append(f"資料停在 {sig.date}，已落後 {lag} {unit}（可能停牌或資料沒更新）")
    vol_ma20 = last.get("vol_ma20")
    min_vol = float(c["min_avg_volume_lots"]) * 1000
    if vol_ma20 is None or pd.isna(vol_ma20) or float(vol_ma20) < min_vol:
        avg = 0 if vol_ma20 is None or pd.isna(vol_ma20) else float(vol_ma20) / 1000
        reasons.append(f"近 20 日平均成交 {avg:,.0f} 張，低於 {c['min_avg_volume_lots']:,} 張，太冷門不好買賣")

    lo = tick(buy_low, "up") if buy_low > 0 else None
    hi = tick(buy_high, "down")
    if lo is None or lo > hi:
        reasons.append("找不到合理的拉回買點（支撐離收盤太近或太遠）")
    elif sig.stop_loss is None or not (sig.stop_loss < lo <= hi < sig.sell_zone[0]):
        reasons.append("停損、買進、賣出價位的先後關係不成立")
    else:
        cost_in = hi * (1 + FEE_RATE)
        reward = sig.sell_zone[0] * (1 - FEE_RATE - TAX_RATE) - cost_in
        risk = cost_in - sig.stop_loss * (1 - FEE_RATE - TAX_RATE)
        raw_rr = reward / risk if risk > 0 else None
        # 用沒四捨五入的值判斷門檻（1.496 不能因為顯示成 1.50 就過關），顯示時才取兩位
        sig.reward_risk = round(raw_rr, 2) if raw_rr is not None else None
        if not reward_risk_ok(raw_rr, c["min_reward_risk"]):
            shown = "無法計算" if raw_rr is None else f"約 {raw_rr:.2f}"
            reasons.append(
                f"扣成本後報酬風險比{shown}（按比例費率估算，未含最低手續費），"
                f"低於 {c['min_reward_risk']}，賺的空間不夠大"
            )

    if not reasons:
        sig.buy_zone = (lo, hi)

    if market_df is not None:
        from stock_agents.signals.market import apply_market_filter, market_config, market_regime

        mcfg = market_config()
        if cfg is not None and "market_filter" in cfg:
            mcfg = {**mcfg, **cfg["market_filter"]}
        if mcfg["enabled"]:
            apply_market_filter(sig, market_regime(market_df, as_of, mcfg),
                                pause_when_unavailable=bool(mcfg.get("pause_when_unavailable")))
    return sig


# ---------------------------------------------------------------- 文字輸出

# 每日卡片、手冊、回測共用的觸發規則（dots 在 #19：卡片和回測要同一套）
STOP_RULE = "收盤跌破才算，隔天開盤出場；盤中跌破但收盤站回不算，跳空或跌停時會賣得更低"
ENTRY_RULE = "開盤落在區間內才買；開盤高於上緣不追，低於下緣（跳空跌破支撐）也不接"


def valid_text(valid_until: Optional[str]) -> str:
    """「只對 X 有效」的 X；沒有休市日曆時不寫日期"""
    if valid_until:
        return f" {valid_until} 這個交易日"
    return "下一個交易日（日期未確認：還沒取得休市日曆，請執行 python main.py holidays）"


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
        lines.append(f"・參考買進區間：{_zone(sig.buy_zone)}（{ENTRY_RULE}）")
        lines.append(f"・只對{valid_text(sig.valid_until)}有效，沒買到就作廢")
    else:
        lines.append("・不列買點：" + "；".join(sig.no_buy_reasons))
    lines.append(f"・參考賣出區間：{_zone(sig.sell_zone)}")
    if sig.stop_loss is not None:
        lines.append(f"・停損參考：{sig.stop_loss:g}（{STOP_RULE}）")
    lines.append("・依據：")
    lines += [f"    {'+' if r.points > 0 else '−' if r.points < 0 else '·'} {r.reason}" for r in sig.rules]
    lines += [f"・{n}" for n in sig.notes]
    return "\n".join(lines)
