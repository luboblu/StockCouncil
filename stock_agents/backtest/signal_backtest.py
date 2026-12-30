"""訊號回測：每日訊號照規則模擬進出，和 0050（含息）用同一套資金規則比較（計畫 §4.4）

只給回測用的虛擬資金規則（不是建議你怎麼配置資金）：
- 起始資金 initial_capital（預設 100 萬），同時最多 max_positions 檔（預設 5）
- 每檔新部位分配「前一日收盤權益 ÷ max_positions」，現金不夠就用剩下的現金；整股計算
- 同一天多檔有買點時，依每日挑選的順序（總分高、成交量大優先）先買
- 閒置現金不計息；手續費 0.1425%（最低 20 元）、證交稅股票 0.3% / ETF 0.1%
- 期末持股以收盤價、扣掉賣出手續費與證交稅估值（修正 A1 發現的期末權益沒扣成本）
- 公司行動（策略和 0050 用同一個口徑）：除權息／分割日前一天收盤還持有才算
  - 現金股利：除息日先記成「應收」（算進權益，但不能拿來買股），有發放日的到了發放日才變成現金；
    沒有發放日就一直是應收
  - 配股、分割、反分割：股數乘上倍數，零股以除權後參考價折成現金；
    策略部位的停損、停利價同步除以倍數（例如 0050 在 2025-06-18 一拆四：200 股 → 800 股）
  - 分割倍數取最接近的簡單分數（188.65 ÷ 47.16 = 4.0002 → 4），差超過 0.1% 就無法公平比較；
    配股比例用每股配股金額 ÷ 10，不用參考價比值
  - 當天除權或分割：漲跌停用換算後的前收判斷；前一天算的買點單位不同，直接作廢並記錄原因
  - 開盤和前一天收盤差超過 15%（台股漲跌幅 10%）卻沒有任何除權息或分割紀錄
    → 視為有沒記錄的公司行動，整份回測標成「無法公平比較」，不判定有沒有贏 0050

成交規則（一律用對策略不利的順序）：
- 第 t 日收盤產生訊號，最早第 t+1 日開盤成交；訊號只對 t+1 有效
- t+1 開盤要落在參考買進區間內才成交：高於上緣不追；低於下緣（跳空跌破支撐）也不接
- 一價到底的漲停（開高低收同價、漲幅約 10%）：買不到；一價到底的跌停：賣不掉，隔天再賣
- 停損是「收盤確認」（和每日卡片、持股警戒同一個規則）：某天收盤低於停損價，
  隔天開盤出場，開盤可能比停損價低很多；盤中跌破但收盤站回不算。買進當天也一樣
- 停利是「盤中觸及」：最高價碰到賣出區間下緣就以 max(開盤, 下緣) 賣出
  （可以先掛限價賣單）；已經決定隔天開盤出場的部位，開盤先賣，不再算停利
- 盤中停利賣出的錢，當天開盤買進時還不能用（開盤比盤中早）
- 開高低收有 0 或空值的列不是報價，和停牌一樣當成沒有 K 線
- 停利 = 進場當時的賣出區間下緣；停損在進場時固定，之後不會往下調
- 持有的股票訊號轉為偏空 → 隔天開盤出場
- 停牌：不假設能用最後收盤價賣掉。部位留著、佔著名額、以最後收盤價估值，現金不會增加；
  連續 max_suspend_days 個交易日沒有成交 → 整份回測標成「無法公平比較」

結論：只有「能公平比較、不是探索性、有 0050 結果」（decision_ready）才寫贏或沒贏 0050；
其他情況標題固定以「探索性結果，不判定策略是否勝過 0050」或「無法公平比較」開頭

資料截點：訊號只用第 t 日（含）以前的 K 線、法人、大盤資料；指標都是只往回看的計算
（移動平均、ewm），所以整段算一次再切到第 t 日，結果和當時算的一樣。測試會插入未來資料驗證。

樣本內外：回測區間前 in_sample_ratio（預設 2/3）是樣本內、其餘是樣本外，兩段各自從
起始資金重新開始，樣本內的交易不會延續到樣本外。報告開頭固定放樣本外結果。

歷史頻率（不是勝率）：有參考買點的訊號，20 個交易日後收盤比訊號當天高的比例；
只算 20 日後仍在同一段期間內的訊號；樣本少於 min_samples 次不顯示百分比。
"""
from __future__ import annotations

import math
from fractions import Fraction
from dataclasses import dataclass, field
from typing import Iterable, Optional

import pandas as pd

from stock_agents.config import CONFIG
from stock_agents.data.indicators import compute_indicators, valid_bars
from stock_agents.signals.engine import FEE_RATE, compute_signal

STOCK_TAX = 0.003
ETF_TAX = 0.001

DEFAULTS = {
    "initial_capital": 1_000_000,
    "max_positions": 5,
    "min_fee": 20,
    "horizon_days": 20,
    "min_samples": 30,
    "in_sample_ratio": 2 / 3,
    "max_suspend_days": 20,
    "max_daily": 15,
    "benchmark": "0050",
    "months": 36,
}


def backtest_config() -> dict:
    cfg = dict(DEFAULTS)
    cfg.update(CONFIG.get("backtest_signals") or {})
    return cfg


# ---------------------------------------------------------------- 費用

def buy_cost(price: float, shares: int, min_fee: float) -> float:
    gross = price * shares
    return gross + max(min_fee, gross * FEE_RATE)


def sell_proceeds(price: float, shares: int, etf: bool, min_fee: float) -> float:
    gross = price * shares
    tax = gross * (ETF_TAX if etf else STOCK_TAX)
    return gross - max(min_fee, gross * FEE_RATE) - tax


# ---------------------------------------------------------------- 配息

def _num(x) -> pd.Series:
    return pd.to_numeric(x, errors="coerce")


def _finish_actions(out: pd.DataFrame, problems: list) -> pd.DataFrame:
    out = out.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    bad = out["date"].isna() | out["cash"].isna() | out["stock_ratio"].isna() | (out["cash"] < 0) | (out["stock_ratio"] < 0)
    if bad.any():
        problems.append(f"{int(bad.sum())} 列日期或金額無法解析")
    out = out[~bad]
    out = out[(out["cash"] > 0) | (out["stock_ratio"] > 0)]
    if "pay_date" not in out.columns:
        out["pay_date"] = pd.NaT
    out["pay_date"] = pd.to_datetime(out["pay_date"], errors="coerce")
    res = out.groupby("date", as_index=False).agg(cash=("cash", "sum"), stock_ratio=("stock_ratio", "sum"),
                                                  pay_date=("pay_date", "max"))
    res.attrs["problems"] = problems
    return res


def normalize_dividends(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """把除權息資料統一成 date / cash（每股現金，元）/ stock_ratio（每股配幾股）

    回傳 None 表示整份格式認不得；個別列有問題時放在 .attrs["problems"]，
    回測會把它列進「無法公平比較」的原因，不會靜默略過（dots 在 #18 第 4 點）。

    支援：
    - 已整理好的 date, cash（可再加 stock_ratio）
    - FinMind TaiwanStockDividendResult（除權息結果）：依 stock_or_cache_dividend 分類
      「息」→ 現金 = stock_and_cache_dividend（沒有就用 before_price − after_price）
      「權」→ 配股比例 = before_price ÷ after_price − 1，不產生現金
      「權息」或其他類型 → 這張表拆不出現金與配股，記為問題
    - FinMind TaiwanStockDividend（股利政策）：CashExDividendTradingDate 為除息日，
      CashEarningsDistribution + CashStatutorySurplus 為每股現金；
      StockExDividendTradingDate 為除權日，StockEarningsDistribution + StockStatutorySurplus
      為每股配股（元，面額 10 元，所以比例 = 金額 ÷ 10）
    """
    if df is None:
        return None
    if df.empty:
        res = pd.DataFrame(columns=["date", "cash", "stock_ratio"])
        res.attrs["problems"] = []
        return res
    cols = set(df.columns)
    problems: list = []
    if {"date", "cash"} <= cols:
        out = pd.DataFrame({"date": df["date"], "cash": _num(df["cash"]),
                            "stock_ratio": _num(df["stock_ratio"]) if "stock_ratio" in cols else 0.0})
    elif {"date", "before_price", "after_price"} <= cols:
        if "stock_or_cache_dividend" not in cols:
            problems.append("除權息結果沒有權／息類型欄位，分不出現金和配股")
            res = pd.DataFrame(columns=["date", "cash", "stock_ratio"])
            res.attrs["problems"] = problems
            return res
        before, after = _num(df["before_price"]), _num(df["after_price"])
        # 上市寫「權／息／權息」，上櫃寫「除權／除息／除權息」（FinMind 文件；真實回傳還沒核對）
        kind = df["stock_or_cache_dividend"].astype(str).str.strip().str.replace(r"^除", "", regex=True)
        amount = _num(df["stock_and_cache_dividend"]) if "stock_and_cache_dividend" in cols else pd.Series(float("nan"), index=df.index)
        cash = pd.Series(0.0, index=df.index)
        ratio = pd.Series(0.0, index=df.index)
        is_cash, is_stock = kind == "息", kind == "權"
        cash[is_cash] = amount[is_cash].where(amount[is_cash] > 0, before[is_cash] - after[is_cash])
        # 配股比例用每股配股金額 ÷ 面額 10 元；參考價比值有取整誤差，只在沒有金額時記成問題
        has_amt = amount > 0
        ratio[is_stock & has_amt] = amount[is_stock & has_amt] / 10
        no_amt = is_stock & ~has_amt
        if no_amt.any():
            problems.append(f"配股沒有每股金額，只能用參考價推算，有取整誤差（{int(no_amt.sum())} 列）")
        other = ~(is_cash | is_stock) | no_amt
        if other.any():
            if (~(is_cash | is_stock)).any():
                kinds = "、".join(sorted(set(kind[~(is_cash | is_stock)])))
                problems.append(f"除權息類型「{kinds}」拆不出現金與配股（{int((~(is_cash | is_stock)).sum())} 列）")
        out = pd.DataFrame({"date": df["date"], "cash": cash, "stock_ratio": ratio})[~other]
    elif {"CashExDividendTradingDate", "CashEarningsDistribution"} <= cols:
        cash = _num(df["CashEarningsDistribution"]).fillna(0)
        if "CashStatutorySurplus" in cols:
            cash = cash + _num(df["CashStatutorySurplus"]).fillna(0)
        pay = df["CashDividendPaymentDate"] if "CashDividendPaymentDate" in cols else pd.NaT
        parts = [pd.DataFrame({"date": df["CashExDividendTradingDate"], "cash": cash, "stock_ratio": 0.0,
                               "pay_date": pay})[cash > 0]]
        if {"StockExDividendTradingDate", "StockEarningsDistribution"} <= cols:
            stock = _num(df["StockEarningsDistribution"]).fillna(0)
            if "StockStatutorySurplus" in cols:
                stock = stock + _num(df["StockStatutorySurplus"]).fillna(0)
            parts.append(pd.DataFrame({"date": df["StockExDividendTradingDate"], "cash": 0.0,
                                       "stock_ratio": stock / 10})[stock > 0])
        out = pd.concat(parts, ignore_index=True)
    else:
        return None
    return _finish_actions(out, problems)


def normalize_splits(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """分割（或反分割）統一成 date / ratio（每 1 單位變成幾單位）；認不得回傳 None

    支援 date, ratio，或 FinMind TaiwanStockSplitPrice 的 before_price / after_price
    （欄位還沒用真實回傳核對）。
    """
    if df is None:
        return None
    if df.empty:
        return pd.DataFrame(columns=["date", "ratio"])
    cols = set(df.columns)
    problems: list = []
    if {"date", "ratio"} <= cols:
        out = pd.DataFrame({"date": df["date"], "ratio": _num(df["ratio"])})
    elif {"date", "before_price", "after_price"} <= cols:
        raw = _num(df["before_price"]) / _num(df["after_price"])
        exact = raw.map(exact_ratio)
        bad = raw.notna() & exact.isna()
        if bad.any():
            problems.append(f"分割比例 {raw[bad].round(4).tolist()} 對不上整數比例，請用官方公告核對")
        out = pd.DataFrame({"date": df["date"], "ratio": exact})
    else:
        return None
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna()
    res = out[out["ratio"] > 0].groupby("date", as_index=False)["ratio"].prod()
    res.attrs["problems"] = problems
    return res


def exact_ratio(raw) -> Optional[float]:
    """參考價推算的倍數有取整誤差（0050：188.65 ÷ 47.16 = 4.0002，公告是 4）；
    換成分母不超過 10 的分數，誤差超過 0.1% 就回傳 None（當作無法確認）"""
    if raw is None or not math.isfinite(raw) or raw <= 0:
        return None
    f = Fraction(raw).limit_denominator(10)
    return float(f) if abs(float(f) - raw) / float(f) <= 0.001 else None


def corporate_actions(dividends: Optional[pd.DataFrame], splits: Optional[pd.DataFrame]) -> dict:
    """{日期: (每股現金, 股數倍數, 現金發放日或 None)}；同一天先算現金（按舊股數）再調整股數"""
    ev: dict = {}
    if dividends is not None and not dividends.empty:
        for _, r in dividends.iterrows():
            d = pd.Timestamp(r["date"])
            c, m, pay = _event(ev.get(d))
            p = r.get("pay_date")
            p = pd.Timestamp(p) if p is not None and not pd.isna(p) else pay
            ev[d] = (c + float(r["cash"]), m * (1 + float(r.get("stock_ratio", 0) or 0)), p)
    if splits is not None and not splits.empty:
        for _, r in splits.iterrows():
            d = pd.Timestamp(r["date"])
            c, m, pay = _event(ev.get(d))
            ev[d] = (c, m * float(r["ratio"]), pay)
    return ev


def _event(ev) -> tuple:
    """(現金, 倍數, 發放日)；也接受舊的 (現金, 倍數)"""
    if not ev:
        return 0.0, 1.0, None
    return (ev[0], ev[1], ev[2] if len(ev) > 2 else None)


GAP_LIMIT = 0.15     # 台股漲跌幅 10%；開盤和前一天收盤差超過 15% 又沒有公司行動紀錄，就是資料沒記到


def unexplained_gaps(price: pd.DataFrame, dates: list, events: dict) -> list:
    """回測期間內，開盤相對前一天收盤跳超過 GAP_LIMIT、卻沒有除權息／分割紀錄的日期"""
    df = valid_bars(price).copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    prev = df["close"].astype(float).shift(1)
    chg = df["open"].astype(float) / prev - 1
    lo, hi = dates[0], dates[-1]
    mask = (df["date"] > lo) & (df["date"] <= hi) & (chg.abs() > GAP_LIMIT)
    return [d for d in df.loc[mask, "date"] if d not in events]


# ---------------------------------------------------------------- 資料結構

@dataclass
class Trade:
    stock_id: str
    entry_date: str
    entry_price: float
    shares: int
    stop: float
    target: float
    exit_date: Optional[str] = None
    exit_price: Optional[float] = None
    exit_reason: str = ""
    dividends: float = 0.0     # 現金股利，加上配股／分割零股折成的現金
    cost: float = 0.0          # 買進總成本（含手續費）
    proceeds: float = 0.0      # 賣出淨額（扣手續費與證交稅）

    @property
    def pnl(self) -> float:
        return round(self.proceeds + self.dividends - self.cost, 0)


@dataclass
class SignalLog:
    date: str
    stock_id: str
    stance: str
    buy_zone: Optional[tuple]
    stop_loss: Optional[float]
    sell_zone: Optional[tuple]


@dataclass
class BenchmarkResult:
    stock_id: str
    final_equity: float
    total_return_pct: float
    max_drawdown_pct: float
    dividends: float


@dataclass
class PeriodResult:
    label: str
    start: str
    end: str
    initial_capital: float
    final_equity: float
    total_return_pct: float
    max_drawdown_pct: float
    trades: list = field(default_factory=list)
    equity: Optional[pd.DataFrame] = None
    signal_log: list = field(default_factory=list)
    freq_samples: int = 0
    freq_up: int = 0
    freq_up_pct: Optional[float] = None      # 樣本不足時為 None
    freq_by_stock: dict = field(default_factory=dict)   # stock_id -> (樣本數, 上漲次數)
    benchmark: Optional[BenchmarkResult] = None
    suspended: list = field(default_factory=list)       # [(股票代號, 最後有成交的日期)] 停牌超過上限的部位
    cancelled: list = field(default_factory=list)       # [(日期, 股票代號, 原因)] 作廢的買點
    dividends_receivable: float = 0.0                    # 期末還沒發放的現金股利（算進權益，不能拿來買股）

    @property
    def beat_benchmark(self) -> Optional[bool]:
        if self.benchmark is None:
            return None
        return self.total_return_pct > self.benchmark.total_return_pct


@dataclass
class SignalBacktestReport:
    in_sample: PeriodResult
    out_sample: PeriodResult
    universe: list
    comparable: bool
    comparability_notes: list = field(default_factory=list)
    exploratory: bool = True
    notes: list = field(default_factory=list)

    @property
    def decision_ready(self) -> bool:
        """這份回測能不能拿來判斷「要不要照著用」：可公平比較、不是探索性、有 0050 結果"""
        return is_decision_ready(self)

    @property
    def headline(self) -> str:
        """給每日報告（C1）引用的一句話；只有 decision_ready 才寫贏或沒贏"""
        o = self.out_sample
        prefix = EXPLORATORY_HEADLINE + "：" if self.exploratory else ""
        if not self.comparable or o.benchmark is None:
            why = "；".join(self.comparability_notes) or "資料不齊"
            return f"{prefix}樣本外 {o.start}～{o.end}：訊號策略 {o.total_return_pct:+.1f}%，無法公平比較（{why}）"
        b = o.benchmark
        body = (f"樣本外 {o.start}～{o.end}：訊號策略 {o.total_return_pct:+.1f}%"
                f"（最大回撤 {o.max_drawdown_pct:.1f}%），0050 含息 {b.total_return_pct:+.1f}%"
                f"（最大回撤 {b.max_drawdown_pct:.1f}%）")
        if not self.decision_ready:
            return prefix + body
        verdict = "贏過" if o.beat_benchmark else "沒有贏過"
        return f"{body}，{verdict} 0050"


EXPLORATORY_HEADLINE = "探索性結果，不判定策略是否勝過 0050"
EXPLORATORY_WARNING = EXPLORATORY_HEADLINE + "（回測用的是現在的股票名單，結果偏樂觀）"


def is_decision_ready(rep) -> bool:
    return bool(rep.comparable) and not rep.exploratory and rep.out_sample.beat_benchmark is not None


def verdict_lines(rep) -> list[str]:
    """每日報告、Telegram、CLI 共用的回測結論提醒；只有 decision_ready 才講贏或沒贏"""
    lines = []
    if not rep.comparable:
        lines.append("回測無法公平比較：" + "；".join(rep.comparability_notes) + "，不判定有沒有贏 0050")
    elif rep.out_sample.beat_benchmark is None:
        lines.append("回測沒有 0050 的結果，不判定有沒有贏 0050")
    elif is_decision_ready(rep) and not rep.out_sample.beat_benchmark:
        lines.append("樣本外回測沒有贏過 0050（含息），請把訊號當參考，不要當保證")
    if rep.exploratory:
        lines.append(EXPLORATORY_WARNING)
    return lines


# ---------------------------------------------------------------- 工具

def _locked(bar: pd.Series, prev_close: Optional[float]) -> Optional[str]:
    """一價到底的漲跌停：回傳 'up' / 'down' / None"""
    if prev_close is None or prev_close <= 0:
        return None
    o, h, l, c = float(bar["open"]), float(bar["max"]), float(bar["min"]), float(bar["close"])
    if not (o == h == l == c):
        return None
    chg = c / prev_close - 1
    if chg >= 0.095:
        return "up"
    if chg <= -0.095:
        return "down"
    return None


def _max_drawdown(values: Iterable[float]) -> float:
    peak, mdd = None, 0.0
    for v in values:
        peak = v if peak is None else max(peak, v)
        if peak and peak > 0:
            mdd = min(mdd, v / peak - 1)
    return round(mdd * 100, 2)


class _Stock:
    """一檔股票的日K與指標，依日期查詢"""

    def __init__(self, stock_id: str, price: pd.DataFrame, chips: Optional[pd.DataFrame], etf: bool):
        self.stock_id = stock_id
        self.etf = etf
        self.ind = compute_indicators(price)
        self.ind["date"] = pd.to_datetime(self.ind["date"])
        self.pos = {d: i for i, d in enumerate(self.ind["date"])}
        self.chips = None
        if chips is not None and not chips.empty:
            c = chips.copy()
            c["date"] = pd.to_datetime(c["date"])
            self.chips = c.sort_values("date")

    def bar(self, d: pd.Timestamp) -> Optional[pd.Series]:
        i = self.pos.get(d)
        return None if i is None else self.ind.iloc[i]

    def prev_close(self, d: pd.Timestamp) -> Optional[float]:
        i = self.pos.get(d)
        if i is None or i == 0:
            return None
        return float(self.ind["close"].iloc[i - 1])

    def last_close_before(self, d: pd.Timestamp) -> tuple[Optional[pd.Timestamp], Optional[float]]:
        sub = self.ind[self.ind["date"] <= d]
        if sub.empty:
            return None, None
        return sub["date"].iloc[-1], float(sub["close"].iloc[-1])

    def signal(self, d: pd.Timestamp, market: Optional[pd.DataFrame], cfg: Optional[dict]):
        i = self.pos[d]
        chips = None
        if self.chips is not None:
            chips = self.chips[self.chips["date"] <= d]
        return compute_signal(self.stock_id, self.ind.iloc[: i + 1], chips_df=chips, cfg=cfg,
                              today=None, market_df=market, etf=self.etf)


# ---------------------------------------------------------------- 單段模擬

def simulate_period(
    stocks: dict,
    dates: list,
    label: str,
    cfg: dict,
    market: Optional[pd.DataFrame] = None,
    dividends: Optional[dict] = None,
    membership: Optional[pd.DataFrame] = None,
    signal_cfg: Optional[dict] = None,
    actions: Optional[dict] = None,
) -> PeriodResult:
    """actions：{股票代號: {日期: (每股現金, 股數倍數)}}；沒給就只用 dividends 的現金股利與配股"""
    from stock_agents.universe import eligible_on, select_daily

    capital = float(cfg["initial_capital"])
    max_pos = int(cfg["max_positions"])
    min_fee = float(cfg["min_fee"])
    horizon = int(cfg["horizon_days"])
    period_end = dates[-1]

    cash = capital
    open_trades: dict[str, Trade] = {}
    exit_next: dict[str, str] = {}   # 收盤後決定、隔天開盤出場的部位與原因
    pending: list = []          # 前一天挑出、今天開盤試買的訊號
    closed: list[Trade] = []
    equity_rows = []
    signal_log: list[SignalLog] = []
    samples: list[tuple[str, pd.Timestamp]] = []
    last_equity = capital
    if actions is None:
        actions = {sid: corporate_actions(df, None) for sid, df in (dividends or {}).items()}
    suspended: dict[str, pd.Timestamp] = {}
    cancelled: list = []
    receivable: list = []        # [(發放日或 None, 金額)]：除息日先記應收，發放日才變成能用的現金
    later_cash = 0.0             # 盤中賣出的錢：今天開盤買進時還不能用

    def close_trade(t: Trade, d: pd.Timestamp, price: float, reason: str, intraday: bool = False):
        nonlocal cash, later_cash
        etf = stocks[t.stock_id].etf
        t.exit_date, t.exit_price, t.exit_reason = str(d.date()), round(price, 2), reason
        t.proceeds = round(sell_proceeds(price, t.shares, etf, min_fee), 2)
        if intraday:
            later_cash += t.proceeds
        else:
            cash += t.proceeds
        closed.append(t)
        open_trades.pop(t.stock_id, None)
        exit_next.pop(t.stock_id, None)

    def mult_on(sid, d) -> float:
        _, m, _ = _event((actions.get(sid) or {}).get(d))
        return m or 1.0

    def adj_prev(sid, d) -> Optional[float]:
        """今天的漲跌停要用換算後的前收：一拆四當天前收 200 → 50"""
        p = stocks[sid].prev_close(d)
        return None if p is None else p / mult_on(sid, d)

    for d in dates:
        # ---- 0. 到了發放日的現金股利變成能用的現金
        still = []
        for pay, amt in receivable:
            if pay is not None and pay <= d:
                cash += amt
            else:
                still.append((pay, amt))
        receivable = still

        # ---- 1. 除權息、分割：前一天收盤持有才算
        for sid, t in open_trades.items():
            ev = (actions.get(sid) or {}).get(d)
            if not ev:
                continue
            cash_ps, mult, pay = _event(ev)
            if cash_ps:
                receivable.append((pay, cash_ps * t.shares))   # 沒有發放日就一直是應收，不拿來買股
                t.dividends += cash_ps * t.shares
            if mult and mult != 1:
                _, prev = stocks[sid].last_close_before(d - pd.Timedelta(days=1))
                new = t.shares * mult
                whole = int(math.floor(new + 1e-9))
                frac_cash = (new - whole) * (prev or 0) / mult     # 零股以除權後參考價折現
                cash += frac_cash
                t.dividends += frac_cash
                t.shares = whole
                t.stop = round(t.stop / mult, 4)
                t.target = round(t.target / mult, 4)

        # ---- 2. 持有部位：開盤與盤中出場
        for sid in list(open_trades):
            t = open_trades[sid]
            s = stocks[sid]
            bar = s.bar(d)
            if bar is None:
                # 停牌：不假設能用最後收盤價賣掉，部位留著、佔著名額
                last_d, _ = s.last_close_before(d)
                if (last_d is not None and sid not in suspended
                        and len([x for x in dates if last_d < x <= d]) >= int(cfg["max_suspend_days"])):
                    suspended[sid] = last_d
                continue
            lock = _locked(bar, adj_prev(sid, d))
            if lock == "down":
                continue          # 跌停鎖死賣不掉
            o, h = float(bar["open"]), float(bar["max"])
            if sid in exit_next:
                close_trade(t, d, o, exit_next[sid])
            elif h >= t.target:
                close_trade(t, d, max(o, t.target), "碰到參考賣出區間，停利", intraday=True)

        # ---- 3. 昨天挑出的買點，今天開盤試買
        for sig in pending:
            sid = sig.stock_id
            if sid in open_trades or len(open_trades) >= max_pos:
                continue
            s = stocks[sid]
            if mult_on(sid, d) != 1:
                cancelled.append((str(d.date()), sid, "今天除權或分割，前一天算的買進區間單位不同，買點作廢"))
                continue
            bar = s.bar(d)
            if bar is None or _locked(bar, adj_prev(sid, d)) == "up":
                continue
            o = float(bar["open"])
            lo, hi = sig.buy_zone
            if not (lo <= o <= hi):
                continue          # 開盤要落在參考買進區間內：高於上緣不追，低於下緣代表跳空跌破支撐，也不接
            budget = min(cash, last_equity / max_pos)
            shares = int(budget // (o * (1 + FEE_RATE)))
            while shares > 0 and buy_cost(o, shares, min_fee) > cash:
                shares -= 1
            if shares <= 0:
                continue
            cost = buy_cost(o, shares, min_fee)
            cash -= cost
            t = Trade(sid, str(d.date()), round(o, 2), shares, sig.stop_loss, sig.sell_zone[0], cost=round(cost, 2))
            open_trades[sid] = t
        pending = []
        cash += later_cash
        later_cash = 0.0

        # ---- 4. 收盤確認停損：收盤低於停損價，隔天開盤出場（和每日卡片、持股警戒同一個規則）
        for sid, t in open_trades.items():
            bar = stocks[sid].bar(d)
            if bar is not None and float(bar["close"]) < t.stop:
                exit_next[sid] = "收盤跌破停損，隔天開盤出場"

        # ---- 5. 收盤後算訊號
        signals = []
        for sid, s in stocks.items():
            ok, _ = eligible_on(sid, d, s.ind, membership)
            if not ok:
                continue
            sig = s.signal(d, market, signal_cfg)
            signals.append(sig)
            signal_log.append(SignalLog(str(d.date()), sid, sig.stance, sig.buy_zone, sig.stop_loss, sig.sell_zone))
            if sid in open_trades and sig.stance == "bearish":
                exit_next.setdefault(sid, "訊號轉為偏空，隔天開盤出場")
            if sig.has_buy_point:
                samples.append((sid, d))
        selection = select_daily(signals, holdings=open_trades.keys(), max_daily=int(cfg["max_daily"]))
        if d != period_end:
            pending = list(selection.featured)

        # ---- 6. 收盤權益
        value = cash + sum(a for _, a in receivable)
        for sid, t in open_trades.items():
            _, c = stocks[sid].last_close_before(d)
            value += t.shares * c
        equity_rows.append({"date": d, "equity": value})
        last_equity = value

    # ---- 期末：持股以收盤價扣出場成本估值
    final = cash + sum(a for _, a in receivable)
    for sid, t in open_trades.items():
        _, c = stocks[sid].last_close_before(period_end)
        final += sell_proceeds(c, t.shares, stocks[sid].etf, min_fee)
    still_open = list(open_trades.values())
    for t in still_open:          # 期末仍持有：以收盤價扣出場成本估值，方便看損益
        last_d, c = stocks[t.stock_id].last_close_before(period_end)
        t.proceeds = round(sell_proceeds(c, t.shares, stocks[t.stock_id].etf, min_fee), 2)
        if last_d is not None and last_d < period_end:
            t.exit_reason = f"期末停牌中（最後成交 {last_d.date()}），以最後收盤價估值，沒有真的賣出"
        else:
            t.exit_reason = "期末仍持有（以收盤價扣出場成本估值）"
    equity = pd.DataFrame(equity_rows)
    if not equity.empty:
        equity.loc[equity.index[-1], "equity"] = final

    # ---- 歷史頻率
    up = 0
    n = 0
    by_stock: dict[str, list] = {}
    for sid, d in samples:
        s = stocks[sid]
        i = s.pos[d]
        j = i + horizon
        if j >= len(s.ind) or s.ind["date"].iloc[j] > period_end:
            continue
        n += 1
        rose = float(s.ind["close"].iloc[j]) > float(s.ind["close"].iloc[i])
        up += int(rose)
        st = by_stock.setdefault(sid, [0, 0])
        st[0] += 1
        st[1] += int(rose)
    pct = round(up / n * 100, 1) if n >= int(cfg["min_samples"]) else None

    return PeriodResult(
        label=label,
        start=str(dates[0].date()),
        end=str(period_end.date()),
        initial_capital=capital,
        final_equity=round(final, 0),
        total_return_pct=round((final / capital - 1) * 100, 2),
        max_drawdown_pct=_max_drawdown(equity["equity"]) if not equity.empty else 0.0,
        trades=closed + still_open,
        equity=equity,
        signal_log=signal_log,
        freq_samples=n,
        freq_up=up,
        freq_up_pct=pct,
        freq_by_stock={k: tuple(v) for k, v in by_stock.items()},
        suspended=[(sid, str(ld.date())) for sid, ld in suspended.items()],
        cancelled=cancelled,
        dividends_receivable=round(sum(a for _, a in receivable), 0),
    )


def simulate_benchmark(price: pd.DataFrame, dates: list, cfg: dict,
                       dividends: Optional[pd.DataFrame], stock_id: str = "0050",
                       splits: Optional[pd.DataFrame] = None) -> Optional[BenchmarkResult]:
    """0050 買進持有：第一天開盤全部買進（整股），除息入帳現金、分割調整股數，期末扣出場成本"""
    df = valid_bars(price).copy()       # 沒有報價（0 元）的日子不算
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["date"] >= dates[0]) & (df["date"] <= dates[-1])].sort_values("date")
    if df.empty:
        return None
    capital = float(cfg["initial_capital"])
    min_fee = float(cfg["min_fee"])
    o = float(df["open"].iloc[0])
    shares = int(capital // (o * (1 + FEE_RATE)))
    while shares > 0 and buy_cost(o, shares, min_fee) > capital:
        shares -= 1
    cash = capital - buy_cost(o, shares, min_fee)
    divs = 0.0
    events = corporate_actions(dividends, splits)
    values = []
    prev_close = None
    for _, row in df.iterrows():
        ev = events.get(row["date"]) if row["date"] != df["date"].iloc[0] else None
        if ev:
            cash_ps, mult, _ = _event(ev)
            if cash_ps:
                cash += cash_ps * shares
                divs += cash_ps * shares
            if mult and mult != 1:
                new = shares * mult
                whole = int(math.floor(new + 1e-9))
                cash += (new - whole) * (prev_close or 0) / mult
                shares = whole
        values.append(cash + shares * float(row["close"]))
        prev_close = float(row["close"])
    final = cash + sell_proceeds(float(df["close"].iloc[-1]), shares, True, min_fee)
    values[-1] = final
    return BenchmarkResult(stock_id, round(final, 0), round((final / capital - 1) * 100, 2),
                           _max_drawdown(values), round(divs, 0))


# ---------------------------------------------------------------- 主函式

def run_signal_backtest(
    prices: dict,
    start,
    end,
    chips: Optional[dict] = None,
    market: Optional[pd.DataFrame] = None,
    dividends: Optional[dict] = None,
    benchmark_price: Optional[pd.DataFrame] = None,
    etf_ids: Iterable[str] = (),
    membership: Optional[pd.DataFrame] = None,
    exploratory: Optional[bool] = None,
    cfg: Optional[dict] = None,
    signal_cfg: Optional[dict] = None,
    splits: Optional[dict] = None,
    subset_note: Optional[str] = None,
) -> SignalBacktestReport:
    """prices：{股票代號: FinMind 日K}；dividends：{股票代號: 配息資料}，None 表示沒抓配息；
    splits：{股票代號: 分割資料}，None 表示沒有分割資料（改用開盤跳空檢查）"""
    c = backtest_config() if cfg is None else {**DEFAULTS, **cfg}
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    etf_set = {str(x) for x in etf_ids}
    chips = chips or {}
    stocks = {sid: _Stock(sid, df, chips.get(sid), sid in etf_set)
              for sid, df in prices.items() if df is not None and not df.empty}

    all_dates = sorted({d for s in stocks.values() for d in s.ind["date"] if start <= d <= end})
    if len(all_dates) < 10:
        raise ValueError("回測期間的交易日太少（不到 10 天），請拉長期間或先抓資料")
    cut = max(1, min(len(all_dates) - 1, int(round(len(all_dates) * float(c["in_sample_ratio"])))))
    periods = [("樣本內", all_dates[:cut]), ("樣本外", all_dates[cut:])]

    norm_divs = None
    if dividends is not None:
        norm_divs = {sid: normalize_dividends(df) for sid, df in dividends.items()}
    norm_splits = {sid: normalize_splits(df) for sid, df in (splits or {}).items()}

    bench_id = str(c["benchmark"])
    comparable = True
    comp_notes = []
    if benchmark_price is None or benchmark_price.empty:
        comparable = False
        comp_notes.append(f"沒有 {bench_id} 的日K")
    if norm_divs is None:
        comparable = False
        comp_notes.append("沒有配息資料（0050 與持股的配息都無法計入）")
    else:
        unknown = [sid for sid, df in norm_divs.items() if df is None]
        if unknown:
            comparable = False
            comp_notes.append(f"配息資料格式認不得：{', '.join(unknown)}")
        missing = [sid for sid in stocks if sid not in norm_divs]
        if missing:
            comparable = False
            comp_notes.append(f"缺少配息資料：{', '.join(missing)}")
        bdiv = norm_divs.get(bench_id)
        span_days = (all_dates[-1] - all_dates[0]).days
        if bdiv is None or (span_days > 400 and bdiv[(bdiv["date"] >= all_dates[0]) & (bdiv["date"] <= all_dates[-1])].empty):
            comparable = False
            comp_notes.append(f"{bench_id} 期間內沒有任何配息紀錄，配息資料可能不齊")
        for sid, df in norm_divs.items():
            probs = df.attrs.get("problems") if df is not None else None
            if probs:
                comparable = False
                comp_notes.append(f"{sid} 配息資料有問題（{'；'.join(probs)}）")

    bad_split = [sid for sid, df in norm_splits.items() if df is None]
    if bad_split:
        comparable = False
        comp_notes.append(f"分割資料格式認不得：{', '.join(bad_split)}")
    for sid, df in norm_splits.items():
        probs = df.attrs.get("problems") if df is not None else None
        if probs:
            comparable = False
            comp_notes.append(f"{sid} 分割資料有問題（{'；'.join(probs)}）")
    actions = {sid: corporate_actions((norm_divs or {}).get(sid), norm_splits.get(sid))
               for sid in set(stocks) | {bench_id}}
    gap_prices = {sid: s for sid, s in prices.items() if sid in stocks}
    if benchmark_price is not None and not benchmark_price.empty:
        gap_prices[bench_id] = benchmark_price
    for sid, p in gap_prices.items():
        gaps = unexplained_gaps(p, all_dates, actions.get(sid, {}))
        if gaps:
            comparable = False
            shown = "、".join(str(g.date()) for g in gaps[:3]) + ("…" if len(gaps) > 3 else "")
            comp_notes.append(f"{sid} 在 {shown} 開盤跳動超過 {GAP_LIMIT:.0%} 卻沒有除權息或分割紀錄，"
                              "疑似有沒記錄的公司行動")

    results = []
    for label, ds in periods:
        r = simulate_period(stocks, ds, label, c, market=market, dividends=norm_divs,
                            membership=membership, signal_cfg=signal_cfg, actions=actions)
        if benchmark_price is not None and not benchmark_price.empty:
            bdiv = (norm_divs or {}).get(bench_id)
            r.benchmark = simulate_benchmark(benchmark_price, ds, c, bdiv, bench_id,
                                             splits=norm_splits.get(bench_id))
        for sid, last_d in r.suspended:
            comparable = False
            comp_notes.append(f"{label} {sid} 從 {last_d} 之後停牌超過 {c['max_suspend_days']} 個交易日，"
                              "部位沒有假設賣出、一直佔著名額")
        results.append(r)
    notes_split = []
    if splits is None:
        notes_split.append("沒有分割資料，改用開盤跳空檢查有沒有漏掉的分割或減資")

    from stock_agents.universe import membership_coverage

    notes = notes_split
    coverage = membership_coverage(membership, prices, all_dates[0], all_dates[-1])
    if membership is not None and coverage:
        exploratory = True          # 名單不完整或行情沒載入：不論呼叫端怎麼說都算探索性
    elif exploratory is None:
        exploratory = bool(coverage)
    if subset_note:
        exploratory = True
        notes.append(subset_note)
    if exploratory:
        why = "；".join(coverage) if membership is not None and coverage else "股票池用的是現在的名單，沒有還原當時的成分股"
        notes.append(f"{why}，結果偏樂觀，只能當探索參考")
    return SignalBacktestReport(results[0], results[1], sorted(stocks), comparable, comp_notes,
                                exploratory, notes)


# ---------------------------------------------------------------- 從資料庫跑

def backtest_from_db(stock_ids: list, months: Optional[int] = None, subset: bool = False):
    """從 SQLite 讀日K、法人、大盤、配息後回測；回傳 (報告或 None, 要顯示的訊息)

    有成分名單時，先依名單找出期間內曾經入選的代號再載入行情（含已被剔除的舊成分股），
    不是從現在的清單裡挑。subset=True 表示使用者只指定了幾檔，結果只代表這幾檔、算探索性。
    """
    from stock_agents.db import database
    from stock_agents.universe import is_etf, load_membership, members_during

    cfg = backtest_config()
    bench_id = str(cfg["benchmark"])
    messages = []

    def load(table: str, sid: str):
        try:
            return database.load_dataframe(table, sid)
        except Exception:  # 還沒抓過資料時資料表不存在
            return None

    prices, chips, divs, splits = {}, {}, {}, {}
    state = {"div_ok": True, "split_ok": True}

    def load_stock(sid: str) -> None:
        price = load("daily_price", sid)
        if price is None or price.empty:
            messages.append(f"{sid}：資料庫沒有日K，略過（先執行 python main.py fetch {sid}）")
            return
        prices[sid] = price
        chips[sid] = load("institutional_investors", sid)
        d = load("dividend_result", sid)
        if d is None:
            state["div_ok"] = False
        divs[sid] = d
        sp = load("split_price", sid)
        if sp is None:
            state["split_ok"] = False
        splits[sid] = sp

    for sid in dict.fromkeys(list(stock_ids) + [bench_id]):
        load_stock(sid)
    if not any(sid in prices for sid in stock_ids):
        messages.append("指定的股票都沒有日K資料，請先執行 python main.py fetch --all")
        return None, messages

    end = max(pd.to_datetime(p["date"]).max() for p in prices.values())
    start = end - pd.DateOffset(months=int(months or cfg["months"]))
    membership = load_membership()
    wanted = list(stock_ids)
    subset_note = None
    if membership is not None and not subset:
        # 歷史模式：期間內曾經入選的都要載入，包括現在清單已經沒有的舊成分股
        hist = members_during(membership, start, end)
        for sid in hist:
            if sid not in prices:
                load_stock(sid)
        wanted = list(dict.fromkeys(wanted + hist))
    elif subset:
        subset_note = f"只回測你指定的 {len(wanted)} 檔，結果只代表這幾檔，不是完整的歷史股票池"
    targets = {sid: p for sid, p in prices.items() if sid in wanted and sid != bench_id or sid in stock_ids}
    market = load("market_index", "TAIEX")
    rep = run_signal_backtest(
        targets, start, end,
        chips=chips,
        market=market if market is not None and not market.empty else None,
        dividends=divs if state["div_ok"] else None,
        benchmark_price=prices.get(bench_id),
        etf_ids=[s for s in prices if is_etf(s)],
        membership=membership,
        cfg=cfg,
        splits=splits if state["split_ok"] else None,
        subset_note=subset_note,
    )
    return rep, messages


# ---------------------------------------------------------------- 文字輸出

def _period_lines(p: PeriodResult, min_samples: int) -> list[str]:
    lines = [f"{p.label}（{p.start} ～ {p.end}）",
             f"  訊號策略：報酬 {p.total_return_pct:+.2f}%，最大回撤 {p.max_drawdown_pct:.2f}%，"
             f"交易 {len(p.trades)} 筆，期末權益 {p.final_equity:,.0f}（已扣出場成本）"]
    if p.benchmark is not None:
        b = p.benchmark
        lines.append(f"  0050 含息：報酬 {b.total_return_pct:+.2f}%，最大回撤 {b.max_drawdown_pct:.2f}%，"
                     f"期間配息 {b.dividends:,.0f} 元")
    if p.freq_up_pct is None:
        lines.append(f"  歷史頻率：有買點的訊號 {p.freq_samples} 次，少於 {min_samples} 次，不顯示上漲比例")
    else:
        lines.append(f"  歷史頻率：有買點的訊號 {p.freq_samples} 次，20 個交易日後上漲 {p.freq_up} 次"
                     f"（{p.freq_up_pct:.1f}%）。這是歷史頻率，不是勝率")
    return lines


def format_signal_backtest(rep: SignalBacktestReport, min_samples: Optional[int] = None) -> str:
    ms = int(backtest_config()["min_samples"] if min_samples is None else min_samples)
    lines = [rep.headline, "=" * 60]
    for v in verdict_lines(rep):
        lines.append("⚠️ " + v)
    if rep.decision_ready and not rep.out_sample.beat_benchmark:
        lines.append("⚠️ 這套訊號目前只能當參考，不建議照著操作。")
    for n in rep.notes:
        lines.append("⚠️ " + n)
    lines.append("")
    lines += _period_lines(rep.out_sample, ms)
    lines.append("")
    lines += _period_lines(rep.in_sample, ms)
    lines += ["", f"股票池（{len(rep.universe)} 檔）：{', '.join(rep.universe)}",
              "虛擬資金規則：起始 100 萬、最多 5 檔、每檔約權益 1/5、整股、閒置現金不計息、"
              "手續費與證交稅都扣、期末扣出場成本（只給回測用，不是配置建議）"]
    trades = rep.out_sample.trades
    if trades:
        lines.append("")
        lines.append("樣本外交易明細（最多 15 筆）:")
        for t in trades[:15]:
            if t.exit_date:
                lines.append(f"  {t.stock_id} {t.entry_date} 買 @{t.entry_price:g} → {t.exit_date} 出 @{t.exit_price:g}"
                             f"  損益 {t.pnl:+,.0f}（{t.exit_reason}）")
            else:
                lines.append(f"  {t.stock_id} {t.entry_date} 買 @{t.entry_price:g} → 期末仍持有，估計損益 {t.pnl:+,.0f}")
    lines.append("\n⚠️ 回測是過去的模擬，不代表未來；系統不會幫你下單。")
    return "\n".join(lines)
