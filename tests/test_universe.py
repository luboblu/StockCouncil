"""股票池與每日挑選：當時可知、下市停牌、排序、上限、ETF 升降單位"""
import numpy as np
import pandas as pd
import pytest

from stock_agents.config import CONFIG
from stock_agents.data.indicators import compute_indicators
from stock_agents.signals import compute_signal, round_to_tick
from stock_agents.signals.engine import Rule, Signal, tick_size
from stock_agents.universe import (
    eligible_on,
    is_etf,
    is_point_in_time,
    load_membership,
    members,
    select_daily,
)

from tests.conftest import make_price_df

CFG = {
    "groups": ["large_cap", "etf"],
    "large_cap": ["2330", "2317"],
    "etf": ["0050"],
    "mid_cap": ["4966"],
    "custom": [],
    "max_daily": 2,
    "membership_file": None,
}


@pytest.fixture(autouse=True)
def fixed_universe(monkeypatch):
    monkeypatch.setitem(CONFIG, "universe", dict(CFG))
    monkeypatch.setitem(CONFIG, "watchlist", ["2317", "2454"])


# ---------------------------------------------------------------- 股票池

def test_members_union_in_order():
    ids = [(m.stock_id, m.group) for m in members(extra=["2603", "2330"])]
    assert ids == [("2330", "large_cap"), ("2317", "large_cap"), ("0050", "etf"),
                   ("2454", "watchlist"), ("2603", "holding")]
    assert "4966" not in [i for i, _ in ids]          # 沒勾的組不納入


def test_etf_flag_and_ticks():
    assert is_etf("0050") and not is_etf("2330")
    assert [tick_size(p, etf=True) for p in (12.3, 49.99, 50, 180)] == [0.01, 0.01, 0.05, 0.05]
    assert round_to_tick(187.33, "down", etf=True) == 187.3
    assert round_to_tick(187.33, "down") == 187.0     # 個股 100~500 元是 0.5


def test_etf_signal_uses_etf_ticks():
    df = compute_indicators(make_price_df(100 * 1.004 ** np.arange(150)))
    s = compute_signal("0050", df, cfg={}, etf=True)
    for p in (*s.buy_zone, s.stop_loss, *s.sell_zone):
        assert round(p / 0.05) * 0.05 == pytest.approx(p)


# ---------------------------------------------------------------- 當時可知

def test_eligibility_listing_suspension_delisting():
    price = make_price_df([100.0] * 10, start="2024-03-01")
    price = price.drop(index=4)                       # 第 5 天停牌
    d = pd.to_datetime(make_price_df([1.0] * 10, start="2024-03-01")["date"])
    assert eligible_on("1", d[0], price) == (True, "")
    assert eligible_on("1", d[4], price)[1] == "當天沒有成交（停牌）"
    assert eligible_on("1", "2024-02-01", price)[1] == "尚未上市或沒有資料"
    assert eligible_on("1", "2024-06-03", price)[1] == "已下市或資料中斷"


def test_membership_file(tmp_path, monkeypatch):
    path = tmp_path / "membership.csv"
    path.write_text("stock_id,start,end\n2330,2020-01-01,\n9999,2020-01-01,2024-03-05\n", encoding="utf-8")
    monkeypatch.setitem(CONFIG["universe"], "membership_file", str(path))
    m = load_membership()
    assert is_point_in_time()
    price = make_price_df([100.0] * 10, start="2024-03-01")
    assert eligible_on("9999", "2024-03-04", price, m)[0]
    assert eligible_on("9999", "2024-03-06", price, m) == (False, "當天不在成分名單內")
    assert eligible_on("2330", "2024-03-06", price, m)[0]


def test_without_membership_is_exploratory():
    assert not is_point_in_time()
    assert load_membership() is None


# ---------------------------------------------------------------- 每日挑選

def sig(sid, score, buy, vol=1000.0):
    s = Signal(stock_id=sid, date="2024-07-29", close=100.0, stance="bullish" if buy else "neutral", score=score)
    s.rules = [Rule("x", 1, "x")]
    s.avg_volume_lots = vol
    if buy:
        s.buy_zone = (95.0, 98.0)
    else:
        s.no_buy_reasons = ["測試"]
    return s


def test_select_daily_ranking_cap_and_holdings():
    signals = [
        sig("A", 4, True, vol=500),
        sig("B", 5, True),
        sig("C", 4, True, vol=900),
        sig("D", 6, False),
        sig("H", -4, False),
    ]
    out = select_daily(signals, holdings=["H"], max_daily=2)
    assert [s.stock_id for s in out.holdings] == ["H"]         # 持股一律列出
    assert [s.stock_id for s in out.featured] == ["B", "C"]    # 分數高者先，同分比成交量
    assert out.dropped_for_cap == 1
    assert [s.stock_id for s in out.others] == ["D", "A"]      # 沒買點與超額的列觀望


def test_select_daily_holding_with_buy_point_not_double_counted():
    out = select_daily([sig("A", 5, True), sig("B", 4, True)], holdings=["A"], max_daily=1)
    assert [s.stock_id for s in out.holdings] == ["A"]
    assert [s.stock_id for s in out.featured] == ["B"]


def test_select_daily_is_deterministic():
    signals = [sig(x, 4, True, vol=700) for x in ("Z", "Y", "X")]
    assert [s.stock_id for s in select_daily(signals, max_daily=3).featured] == ["X", "Y", "Z"]


def test_signal_all_uses_universe(temp_db, random_walk_price, capsys, monkeypatch):
    import sys

    import main
    from stock_agents.db import database

    for sid in ("2330", "0050"):
        database.save_dataframe(random_walk_price.assign(stock_id=sid), "daily_price", sid)
    monkeypatch.setattr(sys, "argv", ["main.py", "signal", "--all"])
    main.main()
    out = capsys.readouterr().out
    assert "2330｜" in out and "0050｜" in out
    assert "請先執行 python main.py fetch 2317" in out
    assert "請先執行 python main.py fetch 2454" in out          # watchlist 也納入
