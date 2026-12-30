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
    # 預設（使用者 12/30 選擇）：大盤資料不能用時暫停新買點，並註明原因
    s = compute_signal("9999", uptrend, cfg={}, market_df=pd.DataFrame(columns=["date", "close"]))
    assert s.stance == "neutral" and not s.has_buy_point
    assert any("沒有大盤資料" in n for n in s.notes)
    assert s.no_buy_reasons[0].startswith("大盤資料不能用")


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


# ---------------------------------------------------------------- 狀態與資料品質（dots 在 #16 的複查）

@pytest.mark.parametrize("bad", [float("nan"), 0.0])
def test_invalid_last_close_is_not_a_regime(market_up, bad):
    df = market_up.tail(60).copy()
    df.loc[df.index[-1], "close"] = bad
    r = market_regime(df, df["date"].iloc[-1], {})
    assert r.bearish is None and r.status == "unavailable"
    assert "空值或 0" in r.reason and "nan" not in r.label.lower()


def test_disabled_filter_report_does_not_claim_all_blocked(uptrend, market_down):
    from tests.test_report import backtest

    from stock_agents.report import daily

    sig = compute_signal("9999", uptrend, cfg={"market_filter": {"enabled": False}}, market_df=market_down)
    assert sig.has_buy_point
    regime = market_regime(market_down, market_down["date"].iloc[-1], {"enabled": False})
    assert regime.status == "disabled" and regime.label == "濾網未啟用"
    rep = daily.build_daily_report([sig], regime=regime, backtest=backtest(beat=True), use_llm=False)
    for text in (daily.format_report_text(rep), daily.format_telegram(rep)):
        assert "不列任何買點" not in text
        assert "大盤濾網沒有啟用" in text
    assert rep.featured


def test_no_market_data_at_all_still_warns(temp_db):
    from tests.conftest import make_price_df

    from stock_agents.db import database
    from stock_agents.report import daily

    database.save_dataframe(make_price_df(100 * 1.004 ** np.arange(150), stock_id="9999"), "daily_price", "9999")
    signals, regime, _ = daily.collect_signals(["9999"], today=pd.Timestamp(make_price_df([1] * 150)["date"].iloc[-1]))
    assert regime is not None and regime.status == "unavailable"
    rep = daily.build_daily_report(signals, regime=regime, use_llm=False)
    assert any("沒有大盤資料" in w and "暫停新的買點" in w for w in rep.warnings)
    assert not rep.featured


def test_pause_when_market_data_unavailable(uptrend):
    empty = pd.DataFrame(columns=["date", "close"])
    keep = compute_signal("9999", uptrend, cfg={"market_filter": {"pause_when_unavailable": False}}, market_df=empty)
    pause = compute_signal("9999", uptrend, cfg={"market_filter": {"pause_when_unavailable": True}}, market_df=empty)
    assert keep.stance == "bullish" and keep.has_buy_point
    assert pause.stance == "neutral" and not pause.has_buy_point
    assert pause.no_buy_reasons[0].startswith("大盤資料不能用")
    assert pause.stop_loss is not None                 # 持股的停損參考照常
