"""回測引擎（Phase 4）—— 歷史重放，嚴防 look-ahead bias

規則：
- 第 t 日收盤後做決策，只能看到 t 日（含）以前的資料
- 買進以 t+1 日開盤價成交（開盤價偏離建議進場價 +2% 以上則放棄）
- 停損/停利以每日高低價檢查；同日同時觸及以停損優先（保守）
- 台股交易成本：買賣手續費各 0.1425%，賣出另加證交稅 0.3%
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import pandas as pd

from stock_agents.config import CONFIG

FEE_RATE = 0.001425
TAX_RATE = 0.003


@dataclass
class Order:
    """收盤後產生、隔日開盤執行的委託"""
    action: str                 # buy / sell
    entry_hint: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None


@dataclass
class Trade:
    entry_date: str = ""
    exit_date: str = ""
    entry_price: float = 0.0
    exit_price: float = 0.0
    shares: int = 0
    pnl: float = 0.0
    exit_reason: str = ""       # stop_loss / take_profit / signal / end


@dataclass
class BacktestResult:
    stock_id: str = ""
    strategy: str = ""
    start: str = ""
    end: str = ""
    equity_curve: pd.DataFrame = None   # columns: date, equity
    trades: list[Trade] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    decisions: int = 0


def _position_size(equity: float, entry: float, stop: float) -> int:
    """部位公式（同 risk.py）：風險金額 ÷ 停損距離，受單一持股上限約束"""
    cfg = CONFIG["risk"]
    per_share_risk = entry - stop
    if per_share_risk <= 0:
        return 0
    shares_by_risk = equity * float(cfg["risk_per_trade"]) / per_share_risk
    shares_by_cap = equity * float(cfg["max_position_pct"]) / entry
    raw = min(shares_by_risk, shares_by_cap)
    if raw >= 1000:
        return int(raw // 1000) * 1000
    return int(raw // 100) * 100


def run_backtest(
    stock_id: str,
    ind_df: pd.DataFrame,
    decide: Callable[[pd.DataFrame, bool], Optional[Order]],
    strategy_name: str,
    freq: int = 5,
    warmup: int = 60,
    progress: Callable[[str], None] = lambda s: None,
) -> BacktestResult:
    """
    ind_df: 已算好指標的完整日K（compute_indicators 輸出）
    decide(as_of_df, holding) -> Order|None
        as_of_df 只包含決策日（含）以前的資料；holding 表示目前是否持倉
    freq: 每幾個交易日做一次決策（LLM 抽樣用）
    """
    capital = float(CONFIG["risk"]["total_capital"])
    cash = capital
    shares = 0
    entry_cost = 0.0
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    pending: Optional[Order] = None
    current_trade: Optional[Trade] = None

    trades: list[Trade] = []
    equity_rows = []
    n_decisions = 0

    df = ind_df.reset_index(drop=True)

    for i in range(warmup, len(df)):
        row = df.iloc[i]
        date_str = str(row["date"].date())
        o, h, l, c = float(row["open"]), float(row["max"]), float(row["min"]), float(row["close"])

        # --- 1. 開盤執行前一日委託 ---
        if pending is not None:
            if pending.action == "buy" and shares == 0:
                hint = pending.entry_hint or o
                if o <= hint * 1.02:  # 開盤價未過度偏離建議進場價
                    size = _position_size(cash, o, pending.stop_loss or o * 0.9)
                    cost = size * o * (1 + FEE_RATE)
                    if size > 0 and cost <= cash:
                        cash -= cost
                        shares = size
                        entry_cost = cost
                        stop_loss = pending.stop_loss
                        take_profit = pending.take_profit
                        current_trade = Trade(entry_date=date_str, entry_price=o, shares=size)
            elif pending.action == "sell" and shares > 0:
                proceeds = shares * o * (1 - FEE_RATE - TAX_RATE)
                cash += proceeds
                current_trade.exit_date = date_str
                current_trade.exit_price = o
                current_trade.pnl = proceeds - entry_cost
                current_trade.exit_reason = "signal"
                trades.append(current_trade)
                shares, current_trade, stop_loss, take_profit = 0, None, None, None
            pending = None

        # --- 2. 盤中停損 / 停利 ---
        if shares > 0:
            exit_price = None
            reason = ""
            if stop_loss is not None and l <= stop_loss:
                exit_price = min(stop_loss, o)  # 跳空低開以開盤價成交
                reason = "stop_loss"
            elif take_profit is not None and h >= take_profit:
                exit_price = max(take_profit, o)
                reason = "take_profit"
            if exit_price is not None:
                proceeds = shares * exit_price * (1 - FEE_RATE - TAX_RATE)
                cash += proceeds
                current_trade.exit_date = date_str
                current_trade.exit_price = exit_price
                current_trade.pnl = proceeds - entry_cost
                current_trade.exit_reason = reason
                trades.append(current_trade)
                shares, current_trade, stop_loss, take_profit = 0, None, None, None

        # --- 3. 收盤後決策（每 freq 個交易日）---
        if (i - warmup) % freq == 0:
            as_of = df.iloc[: i + 1]
            order = decide(as_of, shares > 0)
            n_decisions += 1
            if order is not None:
                if order.action == "buy" and shares == 0:
                    pending = order
                elif order.action == "sell" and shares > 0:
                    pending = order
            if n_decisions % 10 == 0:
                progress(f"  ... {date_str} 已做 {n_decisions} 次決策，權益 {cash + shares * c:,.0f}")

        equity_rows.append({"date": row["date"], "equity": cash + shares * c})

    # --- 期末強制平倉（以最後收盤價）---
    if shares > 0:
        last = df.iloc[-1]
        proceeds = shares * float(last["close"]) * (1 - FEE_RATE - TAX_RATE)
        cash += proceeds
        current_trade.exit_date = str(last["date"].date())
        current_trade.exit_price = float(last["close"])
        current_trade.pnl = proceeds - entry_cost
        current_trade.exit_reason = "end"
        trades.append(current_trade)

    equity_curve = pd.DataFrame(equity_rows)
    return BacktestResult(
        stock_id=stock_id,
        strategy=strategy_name,
        start=str(df.iloc[warmup]["date"].date()),
        end=str(df.iloc[-1]["date"].date()),
        equity_curve=equity_curve,
        trades=trades,
        decisions=n_decisions,
    )
