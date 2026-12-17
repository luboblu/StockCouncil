"""每日訊號報告（計畫第 3 節）：CLI、Telegram、Dashboard 共用同一份內容與提醒

提醒（warnings）只在這裡產生一次，三個介面都從 DailyReport.warnings 取，
所以「無效訊號、樣本不足、無法公平比較、AI 說明失敗」的提醒在三個地方一致。

持股（C2）：股數、成本只在本機顯示（show_holding_details），不送進 LLM（持股的理由一律用
程式模板）、不進 Telegram（只送「哪幾檔有警示」）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from stock_agents.report.explain import Explanations, explain, template_reason
from stock_agents.signals.engine import ENTRY_RULE, STOP_RULE, valid_text

DISCLAIMER = "⚠️ 僅供參考，不是投資建議；系統不會幫你下單。"

GLOSSARY = [
    "參考買進區間：股價拉回到這個範圍才考慮買，開盤就高於上緣代表追高，不買",
    "停損參考：事先決定「收盤跌破這裡就認錯、隔天開盤賣出」的價格；跌停或跳空時會賣得更低",
    "參考賣出區間：漲到這裡可以考慮分批賣出、把獲利放進口袋",
    "歷史頻率：過去出現類似訊號後 20 個交易日上漲的比例，不是勝率，也不保證下次一樣",
]


@dataclass
class StockCard:
    signal: object
    name: str
    reason: str
    reason_source: str           # llm / template
    frequency: Optional[str]     # 只有有買點的卡片才有
    holding: object = None       # portfolio.Holding（只有持股卡片）
    stop: object = None          # portfolio.StopInfo
    is_holding: bool = False

    @property
    def alert(self) -> bool:
        """持股警示：收盤低於警戒價，或狀態偏空"""
        if not self.is_holding:
            return False
        return bool(self.alert_reasons)

    @property
    def alert_reasons(self) -> list[str]:
        """警示原因（短詞，推播也用；不含股數、成本）"""
        if not self.is_holding:
            return []
        out = []
        if self.stop is not None and self.stop.price is not None and self.signal.close < self.stop.price:
            out.append("收盤跌破警戒價")
        if self.signal.stance == "bearish":
            out.append("訊號轉為偏空")
        return out


@dataclass
class DailyReport:
    as_of: str
    valid_for: Optional[str]
    market_line: str
    featured: list = field(default_factory=list)
    others: list = field(default_factory=list)
    holdings: list = field(default_factory=list)
    dropped_for_cap: int = 0
    max_daily: int = 15
    warnings: list = field(default_factory=list)
    backtest_headline: Optional[str] = None
    holdings_note: Optional[str] = None


# ---------------------------------------------------------------- 提醒

def build_warnings(backtest=None, regime=None, explanations: Optional[Explanations] = None,
                   n_featured: int = 0, calendar_missing: bool = False) -> list[str]:
    w = []
    if calendar_missing:
        w.append("還沒有台股休市日曆，訊號的有效日期未確認；請執行 python main.py holidays")
    if backtest is None:
        w.append("這套訊號還沒有回測結果，沒有經過歷史驗證，請只當參考")
    else:
        from stock_agents.backtest.signal_backtest import verdict_lines

        w.extend(verdict_lines(backtest))   # 和 CLI 共用：只有可判定時才講贏或沒贏 0050
    if regime is not None and regime.bearish is None:
        w.append(regime.reason)
    elif regime is not None and regime.bearish:
        w.append(f"大盤偏空（{regime.reason}），今天不列任何買點")
    if n_featured == 0:
        w.append("今天沒有符合條件的參考買點，觀望也是一種選擇")
    if explanations is not None and explanations.note:
        w.append(explanations.note)
    return w


# ---------------------------------------------------------------- 歷史頻率

def frequency_text(stock_id: str, backtest, min_samples: int, horizon: int = 20) -> str:
    if backtest is None:
        return "歷史頻率：還沒有回測資料"
    n = up = 0
    start = end = None
    for p in (backtest.in_sample, backtest.out_sample):
        s = p.freq_by_stock.get(stock_id)
        if s:
            n += s[0]
            up += s[1]
        start = start or p.start
        end = p.end
    if n < min_samples:
        return f"歷史頻率：{start}～{end} 類似訊號只有 {n} 次，少於 {min_samples} 次，不顯示比例"
    return (f"歷史頻率（不是勝率）：{start}～{end} 出現類似訊號 {n} 次，"
            f"{horizon} 個交易日後上漲的有 {up / n * 100:.0f}%")


# ---------------------------------------------------------------- 組報告

def build_daily_report(signals: list, regime=None, backtest=None, names: Optional[dict] = None,
                       use_llm: bool = True, holdings=(), max_daily: Optional[int] = None,
                       min_samples: Optional[int] = None, stops: Optional[dict] = None,
                       holdings_note: Optional[str] = None) -> DailyReport:
    from stock_agents.backtest.signal_backtest import backtest_config
    from stock_agents.universe import select_daily, universe_config

    names = names or {}
    n_max = universe_config()["max_daily"] if max_daily is None else max_daily
    ms = int(backtest_config()["min_samples"] if min_samples is None else min_samples)
    held = {h if isinstance(h, str) else h.stock_id: (None if isinstance(h, str) else h) for h in holdings}
    stops = stops or {}
    selection = select_daily(signals, holdings=held.keys(), max_daily=n_max)
    # 持股不送進 LLM：持股的理由用程式模板
    exp = explain(selection.featured + selection.others, names, use_llm=use_llm)
    for s in selection.holdings:
        exp.texts[s.stock_id] = template_reason(s)
        exp.sources[s.stock_id] = "template"

    def card(sig, with_freq=False):
        h = held.get(sig.stock_id)
        name = names.get(sig.stock_id, "") or (h.name if h is not None else "")
        return StockCard(sig, name, exp.texts[sig.stock_id], exp.sources[sig.stock_id],
                         frequency_text(sig.stock_id, backtest, ms) if with_freq else None,
                         holding=h, stop=stops.get(sig.stock_id), is_holding=sig.stock_id in held)

    as_of = max((s.date for s in signals), default="")
    valid = max((s.valid_until for s in signals if s.valid_until), default=None)
    if regime is None:
        market_line = "大盤：沒有資料，未套用大盤濾網"
    else:
        market_line = f"大盤：{regime.label}（{regime.reason}）"
    return DailyReport(
        as_of=as_of,
        valid_for=valid,
        market_line=market_line,
        featured=[card(s, True) for s in selection.featured],
        others=[card(s) for s in selection.others],
        holdings=[card(s) for s in selection.holdings],
        dropped_for_cap=selection.dropped_for_cap,
        max_daily=n_max,
        warnings=build_warnings(backtest, regime, exp, len(selection.featured),
                                calendar_missing=any(s.valid_until is None and s.stance != "insufficient"
                                                     for s in signals)),
        backtest_headline=backtest.headline if backtest is not None else None,
        holdings_note=holdings_note,
    )


# ---------------------------------------------------------------- 文字輸出

def _zone(z) -> str:
    return f"{z[0]:g}–{z[1]:g}" if z else "—"


def holding_lines(c: StockCard, show_details: bool = True) -> list[str]:
    s = c.signal
    title = f"{s.stock_id} {c.name}".strip()
    lines = [f"{title}｜{s.date} 收盤 {s.close:g}｜{s.stance_label}"]
    h = c.holding
    if show_details and h is not None:
        cost = f"，成本 {h.cost:g}" if h.cost is not None else ""
        lines.append(f"・持有 {h.shares:,} 股{cost}")
    stop = c.stop
    if stop is None or stop.price is None:
        lines.append("・未設定停損（可在 config.yaml 的 portfolio.stops 設定你的警戒價）")
    elif s.close < stop.price:
        lines.append(f"・🔔 收盤 {s.close:g} 低於{stop.label}（{s.date} 資料；依收盤確認的規則，隔天開盤出場）")
    else:
        lines.append(f"・{stop.label}")
    if s.stance == "bearish":
        lines.append("・🔔 訊號轉為偏空：短中期走勢轉弱（原因見下方理由），可以考慮減碼或出場")
    if c.alert:
        lines.append("・明天不一定能按這個價位賣出，是否出場由你決定")
    lines.append(f"・參考賣出區間：{_zone(s.sell_zone)}")
    lines.append(f"・理由：{c.reason}")
    return lines


def card_lines(c: StockCard) -> list[str]:
    s = c.signal
    title = f"{s.stock_id} {c.name}".strip()
    lines = [f"{title}｜收盤 {s.close:g}｜{s.stance_label}"]
    if s.buy_zone:
        lines += [
            f"・參考買進區間：{_zone(s.buy_zone)}（{ENTRY_RULE}）",
            f"・參考賣出區間：{_zone(s.sell_zone)}（盤中碰到下緣就可以賣，可先掛限價賣單）",
            f"・停損參考：{s.stop_loss:g}（{STOP_RULE}）",
            f"・只對{valid_text(s.valid_until)}有效；開盤不在 {_zone(s.buy_zone)} 之間就不買，沒買到就作廢",
        ]
    elif s.stance != "insufficient" and s.no_buy_reasons:
        lines.append("・不列買點：" + "；".join(s.no_buy_reasons[:2]))
    lines.append(f"・理由：{c.reason}")
    if c.frequency:
        lines.append(f"・{c.frequency}")
    return lines


def format_report_text(rep: DailyReport, show_holding_details: bool = True) -> str:
    lines = [f"📈 StockCouncil 每日訊號（{rep.as_of} 盤後，供 {rep.valid_for or '下一個交易日（日期未確認）'} 參考）",
             rep.market_line]
    if rep.backtest_headline:
        lines.append(f"回測：{rep.backtest_headline}")
    lines += [f"⚠️ {w}" for w in rep.warnings]
    if rep.holdings_note:
        lines.append(f"（{rep.holdings_note}）")
    if rep.holdings:
        lines += ["", "【你手上的股票】"]
        if not show_holding_details:
            lines.append("  （股數與成本只在終端機或網頁顯示，不寫進日誌）")
        for c in rep.holdings:
            lines += ["  " + x for x in holding_lines(c, show_holding_details)] + [""]
    lines += ["", "【有參考買點】"]
    if rep.featured:
        for c in rep.featured:
            lines += ["  " + x for x in card_lines(c)] + [""]
    else:
        lines.append("  今天沒有\n")
    if rep.dropped_for_cap:
        lines.append(f"（另有 {rep.dropped_for_cap} 檔有買點，超過每日 {rep.max_daily} 檔上限，列在觀望）")
    if rep.others:
        lines.append("【觀望】")
        for c in rep.others:
            lines.append(f"  {c.signal.stock_id} {c.name}".rstrip() + f"：{c.signal.stance_label}，{c.reason}")
    lines += ["", "📖 名詞："] + [f"  {g}" for g in GLOSSARY] + ["", DISCLAIMER]
    return "\n".join(lines)


def format_telegram(rep: DailyReport) -> str:
    """推播摘要：提醒與有買點的股票；不含任何持股明細"""
    lines = [f"📈 StockCouncil {rep.as_of} 盤後訊號（供 {rep.valid_for or '下一個交易日（日期未確認）'}）", rep.market_line]
    lines += [f"⚠️ {w}" for w in rep.warnings]
    if rep.holdings:
        flagged = [f"{c.signal.stock_id}（{'、'.join(c.alert_reasons)}）" for c in rep.holdings if c.alert]
        if flagged:
            lines.append(f"🔔 持股警示：{', '.join(flagged)}，明細請看本機報告")
    if rep.featured:
        lines.append("有參考買點：")
        for c in rep.featured:
            s = c.signal
            lines.append(f"・{s.stock_id} {c.name}".rstrip()
                         + f" 買 {_zone(s.buy_zone)}／賣 {_zone(s.sell_zone)}／停損 {s.stop_loss:g}")
        lines.append("開盤在買進區間內才買；停損看收盤，跌破就隔天開盤賣，不保證成交價")
    lines.append(f"觀望 {len(rep.others)} 檔")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


# ---------------------------------------------------------------- 從資料庫組

def collect_signals(stock_ids: list, today=None):
    """從 SQLite 讀資料、算訊號；回傳 (signals, regime, 沒資料的代號)"""
    from stock_agents.data.indicators import compute_indicators
    from stock_agents.db import database
    from stock_agents.signals import compute_signal, market_regime
    from stock_agents.universe import is_etf

    def load(table, sid):
        try:
            return database.load_dataframe(table, sid)
        except Exception:
            return pd.DataFrame()

    if today is None:
        today = pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None).normalize()
    market = load("market_index", "TAIEX")
    regime = market_regime(market, today) if not market.empty else None
    signals, missing = [], []
    for sid in stock_ids:
        price = load("daily_price", sid)
        if price.empty:
            missing.append(sid)
            continue
        signals.append(compute_signal(sid, compute_indicators(price), chips_df=load("institutional_investors", sid),
                                      today=today, market_df=market if not market.empty else None,
                                      etf=is_etf(sid)))
    return signals, regime, missing
