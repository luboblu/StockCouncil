"""訊號回測（B3）：成交規則、資金曲線、0050 比較、防偷看（全部離線假資料）"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stock_agents.backtest import signal_backtest as sb
from stock_agents.signals.engine import Signal
from tests.conftest import make_price_df

CFG = {**sb.DEFAULTS, "max_positions": 1, "max_suspend_days": 3}


def bars(rows, start="2025-01-02", stock_id="1111"):
    """rows: [(open, high, low, close), ...] → FinMind 日K"""
    dates = pd.bdate_range(start=start, periods=len(rows))
    o, h, l, c = zip(*rows)
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"), "stock_id": stock_id, "Trading_Volume": 2_000_000,
        "Trading_money": 0, "open": o, "max": h, "min": l, "close": c, "spread": 0.0, "Trading_turnover": 1,
    })


class StubStock(sb._Stock):
    """只在指定日期給「有買點」的訊號，其餘中性；用來單獨驗成交規則"""

    def __init__(self, price, signal_days=(0,), bearish_days=(), buy=(95, 100), stop=90, target=120):
        super().__init__("1111", price, None, etf=False)
        self.signal_dates = {self.ind["date"].iloc[i] for i in signal_days}
        self.bearish_dates = {self.ind["date"].iloc[i] for i in bearish_days}
        self.buy, self.stop, self.target = buy, stop, target

    def signal(self, d, market, cfg):
        close = float(self.bar(d)["close"])
        if d in self.bearish_dates:
            return Signal("1111", str(d.date()), close, "bearish", score=-4)
        if d in self.signal_dates:
            return Signal("1111", str(d.date()), close, "bullish", score=4, buy_zone=self.buy,
                          stop_loss=self.stop, sell_zone=(self.target, self.target + 2), avg_volume_lots=2000)
        return Signal("1111", str(d.date()), close, "neutral", score=0)


def run(rows, **kw):
    stock = StubStock(bars(rows), **kw)
    dates = list(stock.ind["date"])
    return sb.simulate_period({"1111": stock}, dates, "test", CFG)


FLAT = (100, 101, 99, 100)


# ---------------------------------------------------------------- 成交規則

def test_gap_above_buy_zone_does_not_fill():
    r = run([FLAT, (101, 103, 96, 98), FLAT, FLAT])
    assert r.trades == []


def test_open_below_stop_does_not_buy():
    r = run([FLAT, (89, 92, 88, 91), FLAT, FLAT])
    assert r.trades == []


def test_fill_at_open_inside_zone():
    r = run([FLAT, (98, 101, 97, 100), FLAT, FLAT])
    t = r.trades[0]
    assert t.entry_price == 98 and t.exit_date is None
    assert t.shares == int(1_000_000 // (98 * (1 + sb.FEE_RATE)))


def test_intraday_dip_below_stop_but_close_above_keeps_position():
    # dots 的例子：停損 90、盤中最低 85、收盤 100 → 收盤確認制不出場（和卡片說的一樣）
    r = run([FLAT, (98, 101, 97, 100), (100, 101, 85, 100), FLAT])
    t = r.trades[0]
    assert t.exit_date is None


def test_close_below_stop_exits_next_open():
    rows = [FLAT, (98, 101, 97, 100), (95, 96, 85, 88), (87, 89, 86, 88), FLAT]
    t = run(rows).trades[0]
    assert t.exit_date == str(pd.bdate_range("2025-01-02", periods=5)[3].date())
    assert t.exit_price == 87 and "收盤跌破停損" in t.exit_reason


def test_entry_day_close_below_stop_exits_next_open():
    rows = [FLAT, (98, 101, 85, 89), (88, 90, 87, 89), FLAT]
    t = run(rows).trades[0]
    assert t.entry_date != t.exit_date
    assert t.exit_price == 88 and "收盤跌破停損" in t.exit_reason


def test_next_open_can_be_far_below_stop():
    rows = [FLAT, (98, 101, 97, 100), (92, 93, 85, 86), (80, 82, 78, 81), FLAT]
    t = run(rows).trades[0]
    assert t.exit_price == 80          # 隔天跳空，賣得比停損價 90 低很多


def test_target_touched_intraday_sells_before_close_check():
    # 同一根 K 線最高碰到停利、收盤跌破停損：盤中已經賣在停利價
    r = run([FLAT, (98, 101, 97, 100), (100, 125, 85, 88), FLAT])
    t = r.trades[0]
    assert t.exit_price == 120 and "停利" in t.exit_reason


def test_open_below_buy_zone_low_does_not_fill():
    # 區間 100–105、停損 95：開盤 97 是跳空跌破支撐，不接
    r = run([FLAT, (97, 99, 96, 98), FLAT, FLAT], buy=(100, 105), stop=95, target=130)
    assert r.trades == []


@pytest.mark.parametrize("open_", [100, 105])
def test_open_at_buy_zone_edges_fills(open_):
    r = run([FLAT, (open_, open_ + 1, open_ - 1, open_), FLAT, FLAT], buy=(100, 105), stop=95, target=130)
    assert r.trades and r.trades[0].entry_price == open_


def test_take_profit_at_target():
    r = run([FLAT, (98, 101, 97, 100), (110, 121, 105, 118), FLAT])
    t = r.trades[0]
    assert t.exit_price == 120 and "停利" in t.exit_reason
    assert t.pnl > 0


def test_locked_limit_up_cannot_buy():
    # 前一天收盤 90.9，隔天一價漲停 99.9（+9.9%），價格在買進區間內也買不到
    r = run([(90.9, 90.9, 90.9, 90.9), (99.9, 99.9, 99.9, 99.9), FLAT], buy=(95, 100))
    assert r.trades == []


def test_locked_limit_down_cannot_sell_until_next_day():
    rows = [FLAT, (98, 101, 97, 100), (90.1, 90.1, 90.1, 90.1), (85, 86, 80, 82), FLAT]
    r = run(rows, stop=91)
    t = r.trades[0]
    # 第 3 天跌停鎖死賣不掉，第 4 天開盤跳空出場
    assert t.exit_date == str(pd.bdate_range("2025-01-02", periods=5)[3].date())
    assert t.exit_price == 85


def test_two_locked_limit_down_days_then_sell():
    rows = [FLAT, (98, 101, 97, 100), (90.1, 90.1, 90.1, 90.1), (81.1, 81.1, 81.1, 81.1), (80, 82, 79, 81), FLAT]
    t = run(rows, stop=91).trades[0]
    assert t.exit_date == str(pd.bdate_range("2025-01-02", periods=6)[4].date())
    assert t.exit_price == 80


def test_bearish_signal_exits_next_open():
    r = run([FLAT, (98, 101, 97, 100), (100, 102, 99, 101), (103, 104, 102, 103), FLAT], bearish_days=(2,))
    t = r.trades[0]
    assert t.exit_price == 103 and "偏空" in t.exit_reason


class AlwaysBuy(sb._Stock):
    """每天都有買點的另一檔，用來看停牌部位有沒有讓出名額"""

    def signal(self, d, market, cfg):
        return Signal(self.stock_id, str(d.date()), 100.0, "bullish", score=4, buy_zone=(95, 105),
                      stop_loss=90, sell_zone=(150, 152), avg_volume_lots=2000)


def test_suspended_position_keeps_slot_and_adds_no_cash():
    # 1111 第 3 天後停牌 25 天；不假設用最後收盤價賣掉、現金不增加、2222 也買不進來
    cfg = {**CFG, "max_suspend_days": 20}
    held = StubStock(bars([FLAT, (98, 101, 97, 100), (100, 101, 99, 97)]))
    other = AlwaysBuy("2222", bars([FLAT] * 28, stock_id="2222"), None, etf=False)
    dates = list(other.ind["date"])
    r = sb.simulate_period({"1111": held, "2222": other}, dates, "test", cfg)
    assert [t.stock_id for t in r.trades] == ["1111"]
    t = r.trades[0]
    assert t.exit_date is None and "停牌" in t.exit_reason and "沒有真的賣出" in t.exit_reason
    eq = r.equity["equity"].tolist()
    cash = 1_000_000 - t.cost
    assert all(abs(v - (cash + t.shares * 97)) < 0.01 for v in eq[3:-1])   # 一直用最後收盤估值，現金不變
    assert r.suspended == [("1111", str(dates[2].date()))]


def test_long_suspension_makes_report_not_comparable(monkeypatch):
    real = sb.simulate_period

    def fake(*a, **kw):
        r = real(*a, **kw)
        r.suspended = [("1101", "2025-03-03")]
        return r

    monkeypatch.setattr(sb, "simulate_period", fake)
    rep = full_run(universe(), exploratory=False)
    assert not rep.comparable and not rep.decision_ready
    assert any("停牌超過" in n for n in rep.comparability_notes)
    assert "無法公平比較" in rep.headline and "贏過" not in rep.headline


def test_final_equity_deducts_exit_costs():
    r = run([FLAT, (98, 101, 97, 100), FLAT, (100, 101, 99, 100)])
    t = r.trades[0]
    cash = 1_000_000 - t.cost
    expected = cash + sb.sell_proceeds(100, t.shares, False, 20)
    assert r.final_equity == round(expected, 0)
    assert r.final_equity < cash + 100 * t.shares


def test_dividend_credited_to_holder():
    stock = StubStock(bars([FLAT, (98, 101, 97, 100), FLAT, FLAT]))
    dates = list(stock.ind["date"])
    divs = {"1111": pd.DataFrame({"date": [dates[2]], "cash": [2.0]})}
    r = sb.simulate_period({"1111": stock}, dates, "test", CFG, dividends=divs)
    t = r.trades[0]
    assert t.dividends == 2.0 * t.shares


# ---------------------------------------------------------------- 費用與配息格式

def test_costs_min_fee_and_etf_tax():
    assert sb.buy_cost(10, 100, 20) == 1000 + 20
    stock = sb.sell_proceeds(100, 1000, False, 20)
    etf = sb.sell_proceeds(100, 1000, True, 20)
    assert round(etf - stock, 2) == round(100_000 * (0.003 - 0.001), 2)


def result_rows(kind, before, after, amount):
    return pd.DataFrame({"date": ["2025-07-18"], "stock_id": ["1111"], "before_price": [before],
                         "after_price": [after], "stock_and_cache_dividend": [amount],
                         "stock_or_cache_dividend": [kind]})


def test_dividend_result_pure_cash():
    res = sb.normalize_dividends(result_rows("息", 190.0, 189.0, 1.0))
    assert res["cash"].tolist() == [1.0] and res["stock_ratio"].tolist() == [0.0]
    assert res.attrs["problems"] == []


def test_dividend_result_pure_stock_adds_shares_not_cash():
    res = sb.normalize_dividends(result_rows("權", 110.0, 100.0, 1.0))
    assert res["cash"].tolist() == [0.0]
    assert round(res["stock_ratio"].iloc[0], 6) == 0.1


def test_dividend_result_mixed_is_reported_not_dropped():
    res = sb.normalize_dividends(result_rows("權息", 110.0, 99.0, 2.0))
    assert res.empty
    assert any("權息" in p for p in res.attrs["problems"])


def test_dividend_result_invalid_rows_are_reported():
    no_type = sb.normalize_dividends(pd.DataFrame({"date": ["2025-07-18"], "before_price": [190.0],
                                                   "after_price": [189.0]}))
    assert no_type.empty and any("類型" in p for p in no_type.attrs["problems"])
    no_amt = sb.normalize_dividends(result_rows("權", 110.0, 100.0, "x"))
    assert no_amt.empty and any("沒有每股金額" in p for p in no_amt.attrs["problems"])
    bad_date = result_rows("息", 190.0, 189.0, 1.0).assign(date=["不是日期"])
    bad = sb.normalize_dividends(bad_date)
    assert bad.empty and any("無法解析" in p for p in bad.attrs["problems"])


def test_dividend_policy_format_cash_and_stock():
    pol = sb.normalize_dividends(pd.DataFrame({
        "CashExDividendTradingDate": ["2025-01-17"], "CashEarningsDistribution": [2.5], "CashStatutorySurplus": [0.5],
        "StockExDividendTradingDate": ["2025-02-03"], "StockEarningsDistribution": [1.0],
    }))
    assert pol["cash"].tolist() == [3.0, 0.0]
    assert pol["stock_ratio"].tolist() == [0.0, 0.1]
    assert sb.normalize_dividends(pd.DataFrame({"foo": [1]})) is None
    assert sb.normalize_dividends(None) is None


def test_normalize_splits():
    sp = sb.normalize_splits(pd.DataFrame({"date": ["2025-06-18"], "before_price": [188.65], "after_price": [47.16]}))
    assert round(sp["ratio"].iloc[0]) == 4
    assert sb.normalize_splits(pd.DataFrame({"foo": [1]})) is None


# ---------------------------------------------------------------- 分割與配股

def test_benchmark_split_keeps_value():
    # 200 元 × 1 → 50 元 × 4，價值不變，不能算成虧損
    flat = bars([(200, 201, 199, 200)] * 4, stock_id="0050")
    split = bars([(200, 201, 199, 200)] * 2 + [(50, 50.25, 49.75, 50)] * 2, stock_id="0050")
    dates = list(pd.to_datetime(flat["date"]))
    sp = pd.DataFrame({"date": [dates[2]], "ratio": [4.0]})
    a = sb.simulate_benchmark(flat, dates, CFG, None)
    b = sb.simulate_benchmark(split, dates, CFG, None, splits=sp)
    assert abs(a.final_equity - b.final_equity) <= 1
    assert abs(a.max_drawdown_pct - b.max_drawdown_pct) < 0.01


def test_strategy_split_adjusts_shares_stop_and_target():
    rows = [FLAT, (98, 101, 97, 100), (25, 25.2, 24.8, 25), (25, 25.2, 24.8, 25), (25, 25.2, 24.8, 25)]
    stock = StubStock(bars(rows))
    dates = list(stock.ind["date"])
    plain = sb.simulate_period({"1111": StubStock(bars(rows))}, dates, "test", CFG)
    assert plain.trades[0].exit_reason.startswith("收盤跌破停損")     # 沒有分割紀錄會被當成暴跌
    r = sb.simulate_period({"1111": stock}, dates, "test", CFG, actions={"1111": {dates[2]: (0.0, 4.0)}})
    t = r.trades[0]
    assert t.exit_date is None
    assert t.stop == 22.5 and t.target == 30
    assert t.shares == 4 * plain.trades[0].shares


def test_stock_dividend_fraction_paid_in_cash():
    rows = [FLAT, (98, 101, 97, 100), (91, 92, 90, 91), (91, 92, 90, 91)]
    stock = StubStock(bars(rows))
    dates = list(stock.ind["date"])
    base = sb.simulate_period({"1111": StubStock(bars(rows))}, dates, "test", CFG,
                              actions={"1111": {}}).trades[0].shares
    r = sb.simulate_period({"1111": stock}, dates, "test", CFG, actions={"1111": {dates[2]: (0.0, 1.1)}})
    t = r.trades[0]
    new = base * 1.1
    assert t.shares == int(new)
    assert abs(t.dividends - (new - int(new)) * 100 / 1.1) < 1e-6


def test_unexplained_gap_marks_not_comparable():
    prices = universe()
    p = prices["0050"].copy()
    cut = len(p) - 80
    for col in ("open", "max", "min", "close"):
        p.loc[cut:, col] = (p.loc[cut:, col] / 4).round(2)          # 一拆四但沒有分割紀錄
    prices["0050"] = p
    rep = full_run(prices)
    assert not rep.comparable
    assert any("疑似有沒記錄的公司行動" in n for n in rep.comparability_notes)
    split_date = p["date"].iloc[cut]
    sp = {"0050": pd.DataFrame({"date": [split_date], "ratio": [4.0]})}
    fixed = full_run(prices, splits=sp)
    assert fixed.comparable, fixed.comparability_notes


# ---------------------------------------------------------------- 完整回測

def universe(n_days=420, seed=3):
    rng = np.random.default_rng(seed)
    prices = {}
    for sid in ["1101", "1102", "1103", "0050"]:
        closes = 100 * np.cumprod(1 + rng.normal(0.0008, 0.018, n_days))
        prices[sid] = make_price_df(closes, stock_id=sid, volume=2_000_000)
    return prices


def chips_for(price, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in price["date"]:
        for name in ("Foreign_Investor", "Investment_Trust"):
            rows.append({"date": d, "name": name, "buy": int(rng.integers(0, 3_000_000)),
                         "sell": int(rng.integers(0, 3_000_000))})
    return pd.DataFrame(rows)


def full_run(prices, chips=None, dividends="default", cfg_override=None, **kw):
    if dividends == "default":
        dividends = {sid: pd.DataFrame(columns=["date", "cash"]) for sid in prices}
        dividends["0050"] = pd.DataFrame({"date": ["2024-07-18", "2025-01-17"], "cash": [1.0, 1.2]})
    return sb.run_signal_backtest(prices, "2024-06-01", "2025-08-29", chips=chips, dividends=dividends,
                                  benchmark_price=prices["0050"], etf_ids=["0050"],
                                  exploratory=kw.pop("exploratory", True), cfg=cfg_override or {}, **kw)


def before(rep, cutoff):
    cutoff = str(pd.Timestamp(cutoff).date())
    logs = [(l.date, l.stock_id, l.stance, l.buy_zone, l.stop_loss, l.sell_zone)
            for p in (rep.in_sample, rep.out_sample) for l in p.signal_log if l.date <= cutoff]
    trades = [(t.stock_id, t.entry_date, t.entry_price, t.shares,
               t.exit_date if t.exit_date and t.exit_date <= cutoff else None)
              for p in (rep.in_sample, rep.out_sample) for t in p.trades if t.entry_date <= cutoff]
    return logs, trades


CUTOFF = "2024-12-02"


def test_report_has_both_periods_and_headline():
    rep = full_run(universe())
    assert rep.in_sample.end < rep.out_sample.start
    assert rep.out_sample.benchmark is not None and rep.comparable
    assert rep.headline.startswith("探索性結果，不判定策略是否勝過 0050：樣本外")
    assert not rep.decision_ready
    text = sb.format_signal_backtest(rep)
    assert "贏過" not in text
    assert "不是勝率" in text or "不顯示上漲比例" in text


def test_only_decision_ready_report_states_verdict():
    rep = full_run(universe(), exploratory=False)
    assert rep.decision_ready
    assert ("，贏過 0050" in rep.headline) or ("，沒有贏過 0050" in rep.headline)
    assert not rep.headline.startswith("探索性")


def test_future_chips_do_not_change_past():
    prices = universe()
    chips = {sid: chips_for(p, i) for i, (sid, p) in enumerate(prices.items())}
    base = full_run(prices, chips)
    leaked = {}
    for sid, c in chips.items():
        c = c.copy()
        future = pd.to_datetime(c["date"]) > pd.Timestamp(CUTOFF)
        c.loc[future, "buy"] = 0          # 未來改成全面賣超
        c.loc[future, "sell"] = 50_000_000
        leaked[sid] = c
    changed = full_run(prices, leaked)
    assert before(base, CUTOFF) == before(changed, CUTOFF)
    assert len(before(base, CUTOFF)[0]) > 100


def test_future_bars_do_not_change_past():
    prices = universe()
    base = full_run(prices)
    edited = {}
    for sid, p in prices.items():
        p = p.copy()
        future = pd.to_datetime(p["date"]) > pd.Timestamp(CUTOFF)
        for col in ("open", "max", "min", "close"):
            p.loc[future, col] = (p.loc[future, col] * 1.5).round(2)   # 未來暴漲
        edited[sid] = p
    changed = full_run(edited)
    assert before(base, CUTOFF) == before(changed, CUTOFF)


def test_missing_dividends_marks_not_comparable():
    rep = full_run(universe(), dividends=None)
    assert not rep.comparable
    assert "無法公平比較" in rep.headline
    assert "無法公平比較" in sb.format_signal_backtest(rep)


def test_missing_0050_dividends_over_long_period_not_comparable():
    prices = universe()
    divs = {sid: pd.DataFrame(columns=["date", "cash"]) for sid in prices}
    rep = full_run(prices, dividends=divs)
    assert not rep.comparable
    assert any("0050" in n for n in rep.comparability_notes)


def test_benchmark_includes_dividends():
    prices = universe()
    with_div = full_run(prices)
    no_div = {sid: pd.DataFrame(columns=["date", "cash"]) for sid in prices}
    without = full_run(prices, dividends=no_div)
    assert with_div.in_sample.benchmark.dividends > 0
    assert with_div.in_sample.benchmark.final_equity > without.in_sample.benchmark.final_equity


def test_frequency_hidden_below_min_samples():
    rep = sb.run_signal_backtest(universe(), "2024-06-01", "2025-08-29", benchmark_price=None,
                                 exploratory=True, cfg={"min_samples": 100_000})
    assert rep.out_sample.freq_up_pct is None
    assert "不顯示上漲比例" in sb.format_signal_backtest(rep, min_samples=100_000)


def test_frequency_only_counts_full_horizon_inside_period():
    rep = full_run(universe())
    o = rep.out_sample
    end = pd.Timestamp(o.end)
    # 期間最後 20 個交易日的買點訊號不能算進樣本
    late = [l for l in o.signal_log if l.buy_zone is not None and pd.Timestamp(l.date) > end - pd.offsets.BDay(20)]
    all_buy = [l for l in o.signal_log if l.buy_zone is not None]
    assert o.freq_samples <= len(all_buy) - len(late)


def test_too_short_period_raises():
    with pytest.raises(ValueError):
        sb.run_signal_backtest(universe(), "2025-08-25", "2025-08-29", cfg={})


# ---------------------------------------------------------------- CLI

def test_backtest_signals_cli(temp_db, capsys, monkeypatch):
    import main
    from stock_agents.db import database

    prices = universe()
    for sid, p in prices.items():
        database.save_dataframe(p, "daily_price", sid)
    monkeypatch.setitem(main.CONFIG, "backtest_signals", {"months": 12})
    main.cmd_backtest_signals(["1101", "1102", "1103"], None)
    out = capsys.readouterr().out
    assert out.startswith("探索性結果，不判定策略是否勝過 0050：樣本外")
    assert "無法公平比較" in out          # 沒抓配息資料


# ---------------------------------------------------------------- 歷史股票池（dots 在 #17 的複查、Slack 12/26 第 8 點）

def membership_csv(tmp_path, text):
    f = tmp_path / "members.csv"
    f.write_text(text, encoding="utf-8")
    return f


def setup_history(temp_db, monkeypatch, tmp_path, csv_text, skip=()):
    from stock_agents.config import CONFIG
    from stock_agents.db import database

    prices = universe()                         # 1101、1102、1103、0050，2024-01-02 起 420 天
    for sid, p in prices.items():
        if sid not in skip:
            database.save_dataframe(p, "daily_price", sid)
    f = membership_csv(tmp_path, csv_text)
    monkeypatch.setitem(CONFIG, "universe", {**(CONFIG.get("universe") or {}), "membership_file": str(f)})
    monkeypatch.setitem(CONFIG, "backtest_signals", {"months": 12})
    return prices


def test_history_mode_loads_old_members(temp_db, monkeypatch, tmp_path):
    # 1101 前半段在名單、1102 後半段在名單；今天的清單只剩 1102，1101 前半段仍要被評估
    setup_history(temp_db, monkeypatch, tmp_path,
                  "stock_id,start,end\n1101,2023-01-01,2025-01-31\n1102,2025-02-01,\n")
    rep, _ = sb.backtest_from_db(["1102"], 12)
    assert "1101" in rep.universe
    early = [l for l in rep.in_sample.signal_log if l.stock_id == "1101"]
    late = [l for l in rep.out_sample.signal_log if l.stock_id == "1101"]
    assert early and not late
    assert not rep.exploratory


def test_header_only_membership_stays_exploratory(temp_db, monkeypatch, tmp_path):
    setup_history(temp_db, monkeypatch, tmp_path, "stock_id,start,end\n")
    rep, _ = sb.backtest_from_db(["1101", "1102"], 12)
    assert rep.exploratory and not rep.decision_ready
    assert any("成分名單是空的" in n for n in rep.notes)


def test_member_without_prices_stays_exploratory(temp_db, monkeypatch, tmp_path):
    setup_history(temp_db, monkeypatch, tmp_path,
                  "stock_id,start,end\n1101,2023-01-01,\n1103,2023-01-01,\n", skip=("1103",))
    rep, msgs = sb.backtest_from_db(["1101"], 12)
    assert rep.exploratory and not rep.decision_ready
    assert any("缺行情：1103" in n for n in rep.notes)
    assert "贏過" not in rep.headline


def test_subset_backtest_is_labelled(temp_db, monkeypatch, tmp_path):
    setup_history(temp_db, monkeypatch, tmp_path, "stock_id,start,end\n1101,2023-01-01,\n1102,2023-01-01,\n")
    rep, _ = sb.backtest_from_db(["1101"], 12, subset=True)
    assert rep.universe == ["1101"]
    assert rep.exploratory and any("只回測你指定的 1 檔" in n for n in rep.notes)


def test_membership_coverage_checks():
    from stock_agents.universe import membership_coverage

    prices = universe()
    m = pd.DataFrame({"stock_id": ["1101"], "start": pd.to_datetime(["2023-01-01"]), "end": [pd.NaT]})
    assert membership_coverage(m, prices, "2024-06-01", "2025-06-01") == []
    late = m.assign(start=pd.to_datetime(["2025-01-01"]))
    assert any("才開始" in p for p in membership_coverage(late, prices, "2024-06-01", "2025-06-01"))
    short = {"1101": prices["1101"].iloc[:100]}
    assert any("行情不完整" in p for p in membership_coverage(m, short, "2024-06-01", "2025-06-01"))
    assert membership_coverage(None, prices, "2024-06-01", "2025-06-01") == ["沒有歷史成分名單"]

# ---------------------------------------------------------------- dots 合併後複查（12/22、Slack 12/26 第 5–7 點）

class BuyOn(AlwaysBuy):
    """只在指定的第幾天有買點"""

    def __init__(self, sid, price, days):
        super().__init__(sid, price, None, etf=False)
        self.days = {self.ind["date"].iloc[i] for i in days}

    def signal(self, d, market, cfg):
        if d in self.days:
            return super().signal(d, market, cfg)
        return Signal(self.stock_id, str(d.date()), 100.0, "neutral", score=0)


def test_split_ratio_uses_exact_fraction():
    sp = sb.normalize_splits(pd.DataFrame({"date": ["2025-06-18"], "before_price": [188.65], "after_price": [47.16]}))
    assert sp["ratio"].iloc[0] == 4.0
    assert int(5000 * sp["ratio"].iloc[0]) == 20000        # 用 4.0002 會變 20,001
    odd = sb.normalize_splits(pd.DataFrame({"date": ["2025-06-18"], "before_price": [100.0], "after_price": [29.7]}))
    assert odd.empty and odd.attrs["problems"]


def test_unexact_split_makes_report_not_comparable():
    prices = universe()
    sp = {"0050": pd.DataFrame({"date": ["2025-03-03"], "before_price": [100.0], "after_price": [29.7]})}
    rep = full_run(prices, splits=sp)
    assert not rep.comparable and any("分割資料有問題" in n for n in rep.comparability_notes)


def test_stock_dividend_ratio_uses_amount_not_prices():
    res = sb.normalize_dividends(result_rows("權", 110.0, 100.03, 1.0))   # 參考價取整，比值 0.0997
    assert res["stock_ratio"].tolist() == [0.1]


def test_otc_dividend_type_names():
    assert sb.normalize_dividends(result_rows("除息", 50.0, 49.0, 1.0))["cash"].tolist() == [1.0]
    assert sb.normalize_dividends(result_rows("除權", 55.0, 50.0, 0.5))["stock_ratio"].tolist() == [0.05]
    mixed = sb.normalize_dividends(result_rows("除權息", 55.0, 49.0, 1.5))
    assert mixed.empty and mixed.attrs["problems"]


def test_zero_price_rows_are_not_quotes():
    from stock_agents.data.indicators import valid_bars

    df = bars([FLAT, (0, 0, 0, 0), FLAT])
    assert len(valid_bars(df)) == 2


def test_zero_price_day_does_not_trade_or_stop_out():
    held = StubStock(bars([FLAT, (98, 101, 97, 100), (0, 0, 0, 0), (100, 101, 99, 100), FLAT]), stop=95)
    other = sb._Stock("2222", bars([FLAT] * 5, stock_id="2222"), None, etf=False)
    dates = list(other.ind["date"])
    r = sb.simulate_period({"1111": held, "2222": other}, dates, "test", CFG)
    t = r.trades[0]
    assert t.exit_date is None                       # 沒有在 0 元成交、也沒有被當成跌破停損
    assert min(r.equity["equity"]) > 900_000         # 估值用最後一個有效收盤，不是 0


def test_split_day_uses_adjusted_prev_close_for_limit():
    # 已排定隔天開盤出場；分割日一價 25（前收 100、一拆四 → 換算前收 25）：不能當成跌停鎖死
    rows = [FLAT, (98, 101, 97, 100), FLAT, (25, 25, 25, 25), (25, 25.2, 24.8, 25)]
    stock = StubStock(bars(rows), bearish_days=(2,))
    dates = list(stock.ind["date"])
    r = sb.simulate_period({"1111": stock}, dates, "test", CFG, actions={"1111": {dates[3]: (0.0, 4.0)}})
    t = r.trades[0]
    assert t.exit_date == str(dates[3].date()) and t.exit_price == 25
    # 換算後真的跌停鎖死（25 → 22.5 一價）：照樣賣不掉
    rows[3] = (22.5, 22.5, 22.5, 22.5)
    stock = StubStock(bars(rows), bearish_days=(2,))
    r = sb.simulate_period({"1111": stock}, dates, "test", CFG, actions={"1111": {dates[3]: (0.0, 4.0)}})
    assert r.trades[0].exit_date == str(dates[4].date())


def test_buy_signal_cancelled_across_split():
    rows = [FLAT, (24.5, 25.2, 24.4, 25), (25, 25.2, 24.8, 25)]
    stock = StubStock(bars(rows))                     # 第 0 天買進區間 95–100
    dates = list(stock.ind["date"])
    r = sb.simulate_period({"1111": stock}, dates, "test", CFG, actions={"1111": {dates[1]: (0.0, 4.0)}})
    assert r.trades == []
    assert r.cancelled and "作廢" in r.cancelled[0][2]


def test_intraday_sale_cash_not_used_for_same_day_open_buy():
    # 1111 第 2 天盤中碰到停利 120 才賣掉；2222 前一天的買點在第 2 天開盤就要錢：不能用盤中才拿到的錢
    a = StubStock(bars([FLAT, (98, 101, 97, 100), (100, 125, 99, 110), FLAT]))
    b = BuyOn("2222", bars([FLAT] * 4, stock_id="2222"), days=(1,))
    dates = list(b.ind["date"])
    r = sb.simulate_period({"1111": a, "2222": b}, dates, "test", CFG)
    assert [t.stock_id for t in r.trades] == ["1111"]
    assert r.trades[0].exit_reason.startswith("碰到參考賣出區間")


def test_cash_dividend_is_receivable_until_paid():
    rows = [FLAT, (98, 101, 97, 100), FLAT, FLAT, FLAT]
    stock = StubStock(bars(rows))
    dates = list(stock.ind["date"])
    unpaid = sb.simulate_period({"1111": stock}, dates, "test", CFG, actions={"1111": {dates[2]: (2.0, 1.0)}})
    t = unpaid.trades[0]
    assert unpaid.dividends_receivable == round(2.0 * t.shares)       # 沒有發放日：期末仍是應收
    stock = StubStock(bars(rows))
    paid = sb.simulate_period({"1111": stock}, dates, "test", CFG,
                              actions={"1111": {dates[2]: (2.0, 1.0, dates[3])}})
    assert paid.dividends_receivable == 0
    assert paid.final_equity == unpaid.final_equity                 # 權益一樣，只是能不能拿來買股不同
