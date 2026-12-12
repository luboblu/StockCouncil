"""回測引擎：成交時點、交易成本、停損優先、績效指標"""
import pandas as pd
import pytest

from stock_agents.backtest import engine
from stock_agents.backtest.engine import FEE_RATE, TAX_RATE, Order, run_backtest
from stock_agents.backtest.metrics import compute_metrics
from stock_agents.backtest.strategies import RuleStrategy
from stock_agents.config import CONFIG
from stock_agents.data.indicators import compute_indicators

from tests.conftest import make_price_df


@pytest.fixture(autouse=True)
def fixed_risk_config(monkeypatch):
    monkeypatch.setitem(CONFIG["risk"], "total_capital", 1_000_000)
    monkeypatch.setitem(CONFIG["risk"], "risk_per_trade", 0.02)
    monkeypatch.setitem(CONFIG["risk"], "max_position_pct", 0.20)


class BuyOnceAt:
    """在第 n 次決策時下一次買單，其餘不動作；記錄每次看到的資料長度"""

    def __init__(self, n=0, stop_pct=0.9, tp_pct=None, sell_at=None):
        self.n, self.stop_pct, self.tp_pct, self.sell_at = n, stop_pct, tp_pct, sell_at
        self.calls = 0
        self.seen_last_dates = []

    def __call__(self, as_of, holding):
        self.seen_last_dates.append(as_of["date"].iloc[-1])
        i = self.calls
        self.calls += 1
        last = float(as_of["close"].iloc[-1])
        if i == self.n and not holding:
            tp = last * self.tp_pct if self.tp_pct else None
            return Order(action="buy", entry_hint=last, stop_loss=last * self.stop_pct, take_profit=tp)
        if self.sell_at is not None and i == self.sell_at and holding:
            return Order(action="sell")
        return None


def test_decisions_only_see_past(random_walk_price):
    ind = compute_indicators(random_walk_price)
    strat = BuyOnceAt(n=-1)
    run_backtest("9999", ind, strat, "probe", freq=1, warmup=60)
    # 第 k 次決策只看得到第 60+k 天（含）以前
    expected = list(ind["date"].iloc[60:])
    assert strat.seen_last_dates == expected


def test_buy_fills_next_open_and_charges_costs():
    closes = [100.0] * 70 + [100.0] * 10
    ind = compute_indicators(make_price_df(closes))
    # 讓第 61 天（index 61）開盤價 = 101，確認是用隔日開盤成交
    ind.loc[61, "open"] = 101.0
    strat = BuyOnceAt(n=0, stop_pct=0.9)
    res = run_backtest("9999", ind, strat, "probe", freq=1, warmup=60)
    t = res.trades[0]
    assert t.entry_date == str(ind["date"].iloc[61].date())
    assert t.entry_price == 101.0
    assert t.exit_reason == "end"
    # 進場成本 = 股數 × 開盤價 × (1 + 手續費)；出場 = 股數 × 收盤 × (1 − 手續費 − 證交稅)
    cost = t.shares * 101.0 * (1 + FEE_RATE)
    proceeds = t.shares * 100.0 * (1 - FEE_RATE - TAX_RATE)
    assert t.pnl == pytest.approx(proceeds - cost)
    final = res.equity_curve["equity"].iloc[-1]
    # 期末權益曲線以收盤市值計（未扣出場成本）；pnl 有扣
    assert final == pytest.approx(1_000_000 - cost + t.shares * 100.0)


def test_skip_buy_when_open_gaps_up_more_than_2pct():
    closes = [100.0] * 80
    ind = compute_indicators(make_price_df(closes))
    ind.loc[61, "open"] = 103.0  # 高於建議價 2% 以上
    res = run_backtest("9999", ind, BuyOnceAt(n=0), "probe", freq=1, warmup=60)
    assert res.trades == []


def test_stop_loss_wins_when_both_hit_same_day():
    closes = [100.0] * 80
    ind = compute_indicators(make_price_df(closes))
    # 第 63 天同時跌破停損 95 又碰到停利 110 → 保守取停損
    ind.loc[63, "min"] = 90.0
    ind.loc[63, "max"] = 115.0
    res = run_backtest("9999", ind, BuyOnceAt(n=0, stop_pct=0.95, tp_pct=1.10), "probe", freq=1, warmup=60)
    t = res.trades[0]
    assert t.exit_reason == "stop_loss"
    assert t.exit_price == pytest.approx(95.0)


def test_gap_down_fills_at_open():
    closes = [100.0] * 80
    ind = compute_indicators(make_price_df(closes))
    ind.loc[63, ["open", "min"]] = [88.0, 87.0]
    res = run_backtest("9999", ind, BuyOnceAt(n=0, stop_pct=0.95), "probe", freq=1, warmup=60)
    assert res.trades[0].exit_price == pytest.approx(88.0)


def test_sell_signal_exits_next_open():
    closes = [100.0] * 80
    ind = compute_indicators(make_price_df(closes))
    ind.loc[66, "open"] = 104.0
    res = run_backtest("9999", ind, BuyOnceAt(n=0, sell_at=5), "probe", freq=1, warmup=60)
    t = res.trades[0]
    assert t.exit_reason == "signal"
    assert t.exit_date == str(ind["date"].iloc[66].date())
    assert t.exit_price == 104.0


def test_rule_strategy_trades_on_crossover(up_then_down_price):
    ind = compute_indicators(up_then_down_price)
    res = run_backtest("9999", ind, RuleStrategy().decide, "rule", freq=1, warmup=60)
    assert len(res.trades) >= 1
    first = res.trades[0]
    assert first.entry_date > str(ind["date"].iloc[80].date())  # 上漲段才會進場
    assert res.equity_curve["equity"].notna().all()


def test_metrics_and_benchmark(random_walk_price):
    ind = compute_indicators(random_walk_price)
    res = run_backtest("9999", ind, RuleStrategy().decide, "rule", freq=1, warmup=60)
    bench = random_walk_price[["date", "close"]].copy()
    m = compute_metrics(res, bench)
    for key in ("total_return_pct", "cagr_pct", "max_drawdown_pct", "sharpe", "n_trades", "final_equity"):
        assert key in m
    assert m["max_drawdown_pct"] <= 0
    assert m["n_trades"] == len(res.trades)
    assert "benchmark_return_pct" in m
    assert m["excess_return_pct"] == pytest.approx(m["total_return_pct"] - m["benchmark_return_pct"], abs=0.02)


def test_position_size_helper():
    # 權益 100 萬、進場 100、停損 90 → 風險公式 2000 股，上限 2000 股
    assert engine._position_size(1_000_000, 100, 90) == 2000
    assert engine._position_size(1_000_000, 100, 100) == 0
