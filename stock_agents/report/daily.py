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
    report_as_of: str = ""       # 整份報告最新的資料日期，用來判斷這檔的行情是不是舊的

    @property
    def stale(self) -> bool:
        """這檔持股的行情比報告舊（其他股票有新資料、這檔沒有），或落後太多天"""
        s = self.signal
        if not self.is_holding:
            return False
        behind = bool(self.report_as_of) and str(s.date) < str(self.report_as_of)
        return behind or any(r.startswith("資料停在") for r in (s.no_buy_reasons or []))

    @property
    def price_alert(self) -> bool:
        return (self.stop is not None and self.stop.price is not None
                and self.signal.close < self.stop.price)

    def _reasons(self) -> list[str]:
        out = []
        if self.price_alert:
            out.append("收盤跌破警戒價")
        if self.signal.stance == "bearish":
            out.append("目前評分偏空")
        return out

    @property
    def alert(self) -> bool:
        """持股警示：收盤低於警戒價，或目前評分偏空；行情過期的不算本期警示"""
        return bool(self.alert_reasons)

    @property
    def alert_reasons(self) -> list[str]:
        """本期有效的警示原因（短詞，推播也用；不含股數、成本）"""
        if not self.is_holding or self.stale:
            return []
        return self._reasons()

    @property
    def old_alert_reasons(self) -> list[str]:
        """行情過期時，舊資料曾觸發的條件（另外列，不當成本期警示）"""
        if not self.is_holding or not self.stale:
            return []
        return self._reasons()


@dataclass
class UncheckedHolding:
    """匯入了、但沒有行情可以檢查的持股"""
    holding: object
    reason: str


@dataclass
class DailyReport:
    as_of: str
    valid_for: Optional[str]
    market_line: str
    featured: list = field(default_factory=list)
    others: list = field(default_factory=list)
    holdings: list = field(default_factory=list)
    unchecked: list = field(default_factory=list)     # UncheckedHolding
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
    status = getattr(regime, "status", None) if regime is not None else None
    if status == "disabled":
        w.append(regime.reason)
    elif status == "unavailable":
        from stock_agents.signals.market import market_config

        pause = market_config().get("pause_when_unavailable")
        w.append(regime.reason + ("，暫停新的買點" if pause else "，買點照常列出、沒有經過大盤檢查"))
    elif status == "applied" and regime.bearish:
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
                       holdings_note: Optional[str] = None,
                       missing_reasons: Optional[dict] = None) -> DailyReport:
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
                         holding=h, stop=stops.get(sig.stock_id), is_holding=sig.stock_id in held,
                         report_as_of=as_of)

    as_of = max((s.date for s in signals), default="")
    have = {s.stock_id for s in signals}
    reasons = missing_reasons or {}
    unchecked = [UncheckedHolding(h, reasons.get(sid, "本機沒有這檔的 K 線"))
                 for sid, h in held.items() if sid not in have and h is not None]
    valid = max((s.valid_until for s in signals if s.valid_until), default=None)
    if regime is None:
        market_line = "大盤：沒有資料，未套用大盤濾網"
    else:
        when = f"，{regime.date} 資料" if regime.date and as_of and regime.date != as_of else ""
        market_line = f"大盤：{regime.label}（{regime.reason}{when}）"
    return DailyReport(
        as_of=as_of,
        valid_for=valid,
        market_line=market_line,
        featured=[card(s, True) for s in selection.featured],
        others=[card(s) for s in selection.others],
        holdings=[card(s) for s in selection.holdings],
        unchecked=unchecked,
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
        lines.append(f"・持有 {h.shares:,} 股{cost_text(h)}")
    if c.stale:
        lines.append(f"・⚠️ 行情停在 {s.date}，最新狀態未確認（請先更新資料）")
        if c.old_alert_reasons:
            lines.append(f"・{s.date} 的舊資料曾出現：{'、'.join(c.old_alert_reasons)}（不是今天的警示）")
        lines.append(f"・理由（{s.date} 資料）：{c.reason}")
        return lines
    stop = c.stop
    if stop is None or stop.price is None:
        lines.append("・未設定警戒價（可在 config.yaml 的 portfolio.stops 設定）")
    elif c.price_alert:
        lines.append(f"・🔔 收盤 {s.close:g} 低於{stop.label}（{s.date} 資料；依收盤確認的規則，隔天開盤出場）")
        lines.append("・明天不一定能按這個價位賣出，是否出場由你決定")
    else:
        lines.append(f"・{stop.label}，未觸發價格警示")
    if s.stance == "bearish":
        lines.append("・🔔 目前評分偏空：短中期走勢偏弱（見下方理由），要不要減碼由你決定")
    lines.append(f"・參考賣出區間：{_zone(s.sell_zone)}")
    lines.append(f"・理由：{c.reason}")
    return lines


def cost_text(h) -> str:
    if getattr(h, "cost_incomplete", False):
        return "，成本資料不完整"
    return f"，成本 {h.cost:g}" if h.cost is not None else ""


def unchecked_lines(u: UncheckedHolding, show_details: bool = True) -> list[str]:
    h = u.holding
    title = f"{h.stock_id} {h.name}".strip()
    lines = [f"{title}｜缺行情，未檢查警戒價（{u.reason}）"]
    if show_details:
        lines.append(f"・持有 {h.shares:,} 股{cost_text(h)}")
    lines.append("・沒有價格就不判斷有沒有觸發警示，請先更新這檔的資料")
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
    if rep.holdings or rep.unchecked:
        lines += ["", "【你手上的股票】"]
        if not show_holding_details:
            lines.append("  （股數與成本只在終端機或網頁顯示，不寫進日誌）")
        for c in rep.holdings:
            lines += ["  " + x for x in holding_lines(c, show_holding_details)] + [""]
        for u in rep.unchecked:
            lines += ["  " + x for x in unchecked_lines(u, show_holding_details)] + [""]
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
    n_unchecked = len(rep.unchecked) + sum(1 for c in rep.holdings if c.stale)
    if n_unchecked:   # 不帶代號、股數、成本
        lines.append(f"⚠️ {n_unchecked} 檔持股因缺資料或行情過期沒有檢查，請看本機報告")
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

    reasons: dict = {}

    def load(table, sid, track=False):
        try:
            return database.load_dataframe(table, sid)
        except Exception as e:   # 讀取失敗和「確定沒有資料」要分開說
            if track:
                reasons[sid] = f"讀取資料庫失敗：{type(e).__name__}"
            return pd.DataFrame()

    if today is None:
        today = pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None).normalize()
    from stock_agents.signals.market import market_config

    market = load("market_index", "TAIEX")
    # 沒有大盤資料也要算出「沒有資料、未套用」的狀態，不能直接變成 None（報告會少一條提醒）
    regime = market_regime(market, today, market_config())
    from stock_agents.data.indicators import valid_bars

    signals, missing = [], MissingList()
    for sid in stock_ids:
        price = load("daily_price", sid, track=True)
        if price.empty or valid_bars(price).empty:
            missing.append(sid)
            if sid not in reasons:
                reasons[sid] = "本機沒有這檔的 K 線" if price.empty else "只有 0 元或空白的報價"
            continue
        signals.append(compute_signal(sid, compute_indicators(price), chips_df=load("institutional_investors", sid),
                                      today=today, market_df=market,
                                      etf=is_etf(sid)))
    missing.reasons = reasons
    return signals, regime, missing


class MissingList(list):
    """沒有行情的代號；.reasons 記每檔的原因（讀取失敗或確定沒有資料）"""
    reasons: dict = {}
