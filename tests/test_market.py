"""大盤濾網：判斷、降級、開關、不偷看未來"""
import numpy as np
import pandas as pd
import pytest

from stock_agents.data.indicators import compute_indicators
from stock_agents.signals import compute_signal, market_regime

from tests.conftest import make_price_df


def index_df(closes, start="2024-01-02"):
    dates = pd.bdate_range(start=start, periods=len(closes))
    return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "close": closes})


@pytest.fixture
def uptrend():
    return compute_indicators(make_price_df(100 * 1.004 ** np.arange(150)))


@pytest.fixture
def market_up():
    return index_df(20000 * 1.002 ** np.arange(150))


@pytest.fixture
def market_down():
    return index_df(20000 * 0.998 ** np.arange(150))


def test_regime_up_and_down(market_up, market_down):
    as_of = pd.Timestamp(market_up["date"].iloc[-1])
    up = market_regime(market_up, as_of, {})
    down = market_regime(market_down, as_of, {})
    assert up.bearish is False and up.label == "偏多"
    assert down.bearish is True and down.label == "偏空"
    assert "低於 60 日均線" in down.reason
    assert down.ma == pytest.approx(market_down["close"].tail(60).mean(), abs=0.01)


def test_regime_unknown_cases(market_up):
    last = pd.Timestamp(market_up["date"].iloc[-1])
    assert market_regime(None, last, {}).bearish is None
    assert market_regime(market_up.head(30), pd.Timestamp(market_up["date"].iloc[29]), {}).bearish is None
    stale = market_regime(market_up, last + pd.offsets.BDay(10), {})
    assert stale.bearish is None and "停在" in stale.reason


def test_regime_ignores_future(market_up):
    """as_of 之後的大盤暴跌，不能影響 as_of 當天的判斷"""
    as_of = pd.Timestamp(market_up["date"].iloc[100])
    crashed = market_up.copy()
    crashed.loc[101:, "close"] = 1000
    assert market_regime(crashed, as_of, {}) == market_regime(market_up, as_of, {})


def test_bearish_market_downgrades_bullish(uptrend, market_down):
    s = compute_signal("9999", uptrend, cfg={}, market_df=market_down)
    assert s.stance == "neutral"
    assert not s.has_buy_point
    assert s.no_buy_reasons[0].startswith("大盤偏空")
    assert s.stop_loss is not None                    # 持有者仍有停損參考


def test_bullish_market_keeps_signal(uptrend, market_up):
    with_filter = compute_signal("9999", uptrend, cfg={}, market_df=market_up)
    without = compute_signal("9999", uptrend, cfg={})
    assert with_filter.stance == without.stance == "bullish"
    assert with_filter.buy_zone == without.buy_zone


def test_filter_can_be_turned_off(uptrend, market_down):
    s = compute_signal("9999", uptrend, cfg={"market_filter": {"enabled": False}}, market_df=market_down)
    assert s.stance == "bullish" and s.has_buy_point


def test_missing_market_data_is_noted(uptrend):
    s = compute_signal("9999", uptrend, cfg={}, market_df=pd.DataFrame(columns=["date", "close"]))
    assert s.stance == "bullish"
    assert any("沒有大盤資料" in n for n in s.notes)


def test_bearish_stocks_unchanged(market_down):
    down = compute_indicators(make_price_df(100 * 0.996 ** np.arange(150)))
    assert compute_signal("9999", down, cfg={}, market_df=market_down).stance == "bearish"


def test_signal_command_shows_market(temp_db, random_walk_price, capsys, monkeypatch):
    import sys

    import main
    from stock_agents.db import database

    database.save_dataframe(random_walk_price, "daily_price", "9999")
    today = pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None).normalize()
    dates = pd.bdate_range(end=today, periods=80)
    m = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "close": np.linspace(20000, 18000, 80), "stock_id": "TAIEX"})
    database.save_dataframe(m, "market_index", "TAIEX")
    monkeypatch.setattr(sys, "argv", ["main.py", "signal", "9999"])
    main.main()
    out = capsys.readouterr().out
    assert out.startswith("大盤：偏空")
