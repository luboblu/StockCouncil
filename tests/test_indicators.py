"""技術指標：欄位齊全、數值合理、沒有偷看未來"""
import numpy as np
import pandas as pd
import pytest

from stock_agents.data import indicators

EXPECTED_COLS = [
    "ma5", "ma10", "ma20", "ma60", "rsi14", "k", "d",
    "dif", "macd", "macd_hist", "vol_ma5", "vol_ma20", "vol_ratio", "bias20", "atr14",
]


def test_adds_all_indicator_columns(random_walk_price):
    df = indicators.compute_indicators(random_walk_price)
    for col in EXPECTED_COLS:
        assert col in df.columns, col
    assert len(df) == len(random_walk_price)
    assert pd.api.types.is_datetime64_any_dtype(df["date"])


def test_moving_average_matches_plain_mean(random_walk_price):
    df = indicators.compute_indicators(random_walk_price)
    expected = df["close"].iloc[-20:].mean()
    assert df["ma20"].iloc[-1] == pytest.approx(expected, abs=0.01)
    assert df["ma60"].iloc[:59].isna().all()


def test_oscillators_stay_in_range(random_walk_price):
    df = indicators.compute_indicators(random_walk_price)
    rsi = df["rsi14"].dropna()
    k = df["k"].dropna()
    assert rsi.between(0, 100).all()
    assert k.between(0, 100).all()


def test_sorts_unsorted_input(random_walk_price):
    shuffled = random_walk_price.sample(frac=1, random_state=1)
    df = indicators.compute_indicators(shuffled)
    assert df["date"].is_monotonic_increasing


def test_no_look_ahead(random_walk_price):
    """只用前 200 天算出的指標，必須等於用全部 300 天算出的前 200 天"""
    full = indicators.compute_indicators(random_walk_price)
    part = indicators.compute_indicators(random_walk_price.iloc[:200])
    for col in EXPECTED_COLS:
        a = full[col].iloc[:200].reset_index(drop=True)
        b = part[col].reset_index(drop=True)
        pd.testing.assert_series_equal(a, b, check_names=False)


def test_latest_snapshot_shape(random_walk_price):
    df = indicators.compute_indicators(random_walk_price)
    snap = indicators.latest_snapshot(df)
    assert snap["date"] == str(df["date"].iloc[-1].date())
    assert snap["close"] == pytest.approx(float(df["close"].iloc[-1]))
    assert snap["high_20d"] >= snap["close"] * 0.9
    # 輸出要能直接 json 化（給 LLM）：不能有 numpy 型別或 NaN
    for v in snap.values():
        assert v is None or isinstance(v, (int, float, str))
        if isinstance(v, float):
            assert not np.isnan(v)


def test_atr_matches_true_range_on_constant_bars():
    from tests.conftest import make_price_df

    # 收盤固定 100、高低 ±1% → 真實波動每天 2，ATR 應收斂到 2
    df = indicators.compute_indicators(make_price_df([100.0] * 60, spread=0.01))
    assert df["atr14"].iloc[:13].isna().all()
    assert df["atr14"].iloc[-1] == pytest.approx(2.0, abs=0.01)
