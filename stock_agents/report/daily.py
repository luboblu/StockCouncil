"""每日訊號報告（計畫第 3 節）：CLI、Telegram、Dashboard 共用同一份內容與提醒

提醒（warnings）只在這裡產生一次，三個介面都從 DailyReport.warnings 取，
所以「無效訊號、樣本不足、無法公平比較、AI 說明失敗」的提醒在三個地方一致。

持股（C2）還沒接上：報告先只有「有參考買點」與「觀望」兩段。
Telegram 只送摘要，不送任何持股明細。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from stock_agents.report.explain import Explanations, explain

DISCLAIMER = "⚠️ 僅供參考，不是投資建議；系統不會幫你下單。"

GLOSSARY = [
    "參考買進區間：股價拉回到這個範圍才考慮買，開盤就高於上緣代表追高，不買",
    "停損參考：事先決定「跌到這裡就認錯賣出」的價格；跌停或跳空時不一定能按這個價位賣出",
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


# ---------------------------------------------------------------- 提醒

def build_warnings(backtest=None, regime=None, explanations: Optional[Explanations] = None,
                   n_featured: int = 0) -> list[str]:
    w = []
    if backtest is None:
        w.append("這套訊號還沒有回測結果，沒有經過歷史驗證，請只當參考")
    else:
        if not backtest.comparable:
            w.append("回測無法公平比較：" + "；".join(backtest.comparability_notes) + "，不判定有沒有贏 0050")
        elif not backtest.out_sample.beat_benchmark:
            w.append("樣本外回測沒有贏過 0050（含息），請把訊號當參考，不要當保證")
        if backtest.exploratory:
            w.append("回測用的是現在的股票名單（探索性），結果偏樂觀")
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
                       min_samples: Optional[int] = None) -> DailyReport:
    from stock_agents.backtest.signal_backtest import backtest_config
    from stock_agents.universe import select_daily, universe_config

    names = names or {}
    n_max = universe_config()["max_daily"] if max_daily is None else max_daily
    ms = int(backtest_config()["min_samples"] if min_samples is None else min_samples)
    selection = select_daily(signals, holdings=holdings, max_daily=n_max)
    shown = selection.holdings + selection.featured + selection.others
    exp = explain(shown, names, use_llm=use_llm)

    def card(sig, with_freq=False):
        return StockCard(sig, names.get(sig.stock_id, ""), exp.texts[sig.stock_id], exp.sources[sig.stock_id],
                         frequency_text(sig.stock_id, backtest, ms) if with_freq else None)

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
        warnings=build_warnings(backtest, regime, exp, len(selection.featured)),
        backtest_headline=backtest.headline if backtest is not None else None,
    )


# ---------------------------------------------------------------- 文字輸出

def _zone(z) -> str:
    return f"{z[0]:g}–{z[1]:g}" if z else "—"


def card_lines(c: StockCard) -> list[str]:
    s = c.signal
    title = f"{s.stock_id} {c.name}".strip()
    lines = [f"{title}｜收盤 {s.close:g}｜{s.stance_label}"]
    if s.buy_zone:
        lines += [
            f"・參考買進區間：{_zone(s.buy_zone)}（拉回才買，不追高）",
            f"・參考賣出區間：{_zone(s.sell_zone)}",
            f"・停損參考：{s.stop_loss:g}（收盤跌破代表判斷可能錯了；跌停或跳空時不一定能按這個價位賣出）",
            f"・只對 {s.valid_until} 這個交易日有效；開盤直接高於 {s.buy_zone[1]:g} 就不追，低於 {s.stop_loss:g} 就不買",
        ]
    elif s.stance != "insufficient" and s.no_buy_reasons:
        lines.append("・不列買點：" + "；".join(s.no_buy_reasons[:2]))
    lines.append(f"・理由：{c.reason}")
    if c.frequency:
        lines.append(f"・{c.frequency}")
    return lines


def format_report_text(rep: DailyReport) -> str:
    lines = [f"📈 StockCouncil 每日訊號（{rep.as_of} 盤後，供 {rep.valid_for or '下一個交易日'} 參考）",
             rep.market_line]
    if rep.backtest_headline:
        lines.append(f"回測：{rep.backtest_headline}")
    lines += [f"⚠️ {w}" for w in rep.warnings]
    if rep.holdings:
        lines += ["", "【你手上的股票】"]
        for c in rep.holdings:
            lines += ["  " + x for x in card_lines(c)]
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
    lines = [f"📈 StockCouncil {rep.as_of} 盤後訊號（供 {rep.valid_for or '下一個交易日'}）", rep.market_line]
    lines += [f"⚠️ {w}" for w in rep.warnings]
    if rep.holdings:
        flagged = [c.signal.stock_id for c in rep.holdings if c.signal.stance == "bearish"]
        if flagged:
            lines.append(f"🔔 持股警示：{', '.join(flagged)}（明細請看本機報告）")
    if rep.featured:
        lines.append("有參考買點：")
        for c in rep.featured:
            s = c.signal
            lines.append(f"・{s.stock_id} {c.name}".rstrip()
                         + f" 買 {_zone(s.buy_zone)}／賣 {_zone(s.sell_zone)}／停損 {s.stop_loss:g}")
        lines.append("開盤高於買進區間不追、低於停損不買；停損不保證成交")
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
