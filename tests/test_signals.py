"""訊號引擎：每條規則、價位關係、不偷看未來、結果可重現"""
import numpy as np
import pandas as pd
import pytest

from stock_agents.data.indicators import compute_indicators
from stock_agents.signals import compute_signal, institutional_net, round_to_tick
from stock_agents.signals.engine import DEFAULTS, tick_size

from tests.conftest import make_price_df


def ind(closes, **kw):
    return compute_indicators(make_price_df(closes, **kw))


@pytest.fixture
def uptrend():
    return ind(100 * 1.004 ** np.arange(150))


@pytest.fixture
def downtrend():
    return ind(100 * 0.996 ** np.arange(150))


def chips(dates, nets):
    """FinMind 法人格式：每天兩筆（外資、投信），淨額平均分配"""
    rows = []
    for d, n in zip(dates, nets):
        for name in ("Foreign_Investor", "Investment_Trust"):
            rows.append({"date": d, "stock_id": "9999", "name": name, "buy": max(n, 0) / 2, "sell": max(-n, 0) / 2})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 價位對齊

@pytest.mark.parametrize(
    "price, mode, expected",
    [
        (9.876, "nearest", 9.88),
        (45.12, "nearest", 45.1),
        (45.12, "up", 45.15),
        (87.04, "down", 87.0),
        (123.3, "nearest", 123.5),
        (123.3, "down", 123.0),
        (123.1, "up", 123.5),
        (612.4, "nearest", 612.0),
        (1003.0, "nearest", 1005.0),
        (1003.0, "down", 1000.0),
        (500.0, "down", 500.0),
    ],
)
def test_round_to_tick(price, mode, expected):
    assert round_to_tick(price, mode) == expected


def test_tick_size_boundaries():
    assert [tick_size(p) for p in (9.99, 10, 49.95, 50, 99.9, 100, 499.5, 500, 999, 1000)] == [
        0.01, 0.05, 0.05, 0.1, 0.1, 0.5, 0.5, 1.0, 1.0, 5.0,
    ]


# ---------------------------------------------------------------- 狀態

def test_uptrend_is_bullish_with_buy_zone(uptrend):
    s = compute_signal("9999", uptrend, cfg={})
    assert s.stance == "bullish" and s.stance_label == "偏多"
    assert s.score >= DEFAULTS["bullish_score"]
    assert not s.long_term_bearish
    assert s.buy_zone is not None
    lo, hi = s.buy_zone
    assert s.stop_loss < lo <= hi <= s.close          # 拉回才買、停損在買點下方
    assert s.sell_zone[0] > hi                         # 賣出區間高於買進區間
    assert s.has_buy_point and s.no_buy_reasons == []
    assert s.reward_risk >= DEFAULTS["min_reward_risk"]
    assert s.valid_until > s.date
    assert s.sell_zone[0] <= s.sell_zone[1]
    for p in (lo, hi, s.stop_loss, *s.sell_zone):
        assert round_to_tick(p) == p                   # 都是可以掛單的價位


def test_downtrend_is_bearish_without_buy_zone(downtrend):
    s = compute_signal("9999", downtrend, cfg={})
    assert s.stance == "bearish"
    assert s.long_term_bearish
    assert s.buy_zone is None
    assert s.stop_loss is not None and s.sell_zone is not None   # 持有者仍有參考
    assert any("不是偏多" in n for n in s.no_buy_reasons)


def test_long_term_bearish_blocks_buy_zone(downtrend):
    """就算把偏多門檻調低到讓下跌股也算偏多，長期轉空仍不給買點"""
    s = compute_signal("9999", downtrend, cfg={"bullish_score": -6})
    assert s.stance == "bullish"
    assert s.buy_zone is None
    assert any("長期趨勢轉空" in n for n in s.no_buy_reasons)


def test_reward_risk_guard(uptrend):
    s = compute_signal("9999", uptrend, cfg={"min_reward_risk": 50})
    assert s.stance == "bullish"
    assert s.buy_zone is None
    assert any("報酬風險比" in n for n in s.no_buy_reasons)


def test_insufficient_history():
    s = compute_signal("9999", ind(100 * 1.004 ** np.arange(70)), cfg={})
    assert s.stance == "insufficient"
    assert s.buy_zone is None and s.stop_loss is None


def test_each_rule_has_a_plain_reason(uptrend):
    s = compute_signal("9999", uptrend, cfg={})
    names = [r.name for r in s.rules]
    assert names == ["close_vs_ma20", "ma20_vs_ma60", "close_vs_ma60", "macd_hist", "ma20_slope", "institutional"]
    assert all(r.points in (-1, 0, 1) and r.reason for r in s.rules)
    assert s.score == sum(r.points for r in s.rules)
    assert s.rules[-1].points == 0                     # 沒給法人資料不計分


@pytest.mark.parametrize("net, points", [(3_000_000, 1), (-3_000_000, -1)])
def test_institutional_rule(uptrend, net, points):
    dates = uptrend["date"].dt.strftime("%Y-%m-%d").tail(10)
    s = compute_signal("9999", uptrend, chips_df=chips(dates, [net / 5] * 10), cfg={})
    rule = s.rules[-1]
    assert rule.points == points
    assert "3,000 張" in rule.reason                   # 近 5 日合計，以張為單位


# ---------------------------------------------------------------- 法人計算

def test_institutional_net_ignores_future_and_short_history():
    dates = pd.bdate_range("2024-01-01", periods=8).strftime("%Y-%m-%d")
    df = chips(dates, [100, 100, 100, 100, 100, 100, -10_000, -10_000])
    as_of = pd.Timestamp(dates[5])
    assert institutional_net(df, as_of, 5) == 500      # 第 7、8 天在未來，不能算進來
    assert institutional_net(df, pd.Timestamp(dates[2]), 5) is None   # 不足 5 天
    assert institutional_net(None, as_of, 5) is None


# ---------------------------------------------------------------- 回測安全

def test_same_input_same_output(random_walk_price):
    df = compute_indicators(random_walk_price)
    a = compute_signal("9999", df, cfg={}).to_dict()
    b = compute_signal("9999", df.copy(), cfg={}).to_dict()
    assert a == b


def test_no_look_ahead(random_walk_price):
    full = compute_indicators(random_walk_price)
    for k in (90, 150, 220):
        from_full = compute_signal("9999", full.iloc[:k], cfg={}).to_dict()
        from_part = compute_signal("9999", compute_indicators(random_walk_price.iloc[:k]), cfg={}).to_dict()
        assert from_full == from_part


def test_invariants_hold_every_day(random_walk_price):
    """隨機漫步每一天都檢查價位關係，確保沒有自相矛盾的建議"""
    full = compute_indicators(random_walk_price)
    stances = set()
    for k in range(81, len(full) + 1):
        s = compute_signal("9999", full.iloc[:k], cfg={})
        stances.add(s.stance)
        assert s.stance in ("bullish", "neutral", "bearish")
        assert s.stop_loss < s.close
        assert s.sell_zone[0] <= s.sell_zone[1]
        if s.buy_zone:
            lo, hi = s.buy_zone
            assert s.stance == "bullish" and not s.long_term_bearish
            assert s.stop_loss < lo <= hi <= s.close
            assert s.sell_zone[0] > hi
    assert len(stances) >= 2                           # 這段資料不該永遠同一種狀態


def test_config_section_is_read(uptrend, monkeypatch):
    from stock_agents.config import CONFIG

    monkeypatch.setitem(CONFIG, "signals", {"bullish_score": 7})
    assert compute_signal("9999", uptrend).stance == "neutral"   # 不可能拿到 7 分


# ---------------------------------------------------------------- 文字卡片與 CLI

def test_format_signal_text(uptrend, downtrend):
    from stock_agents.signals import format_signal_text

    up = format_signal_text(compute_signal("2308", uptrend, cfg={}), name="台達電")
    assert up.startswith("2308 台達電｜")
    assert "偏多" in up and "參考買進區間" in up and "停損" in up
    down = format_signal_text(compute_signal("9999", downtrend, cfg={}))
    assert "偏空" in down and "參考買進區間" not in down
    assert "不列買點" in down
    assert "收盤跌破才算" in down


def test_signal_command_reads_db(temp_db, random_walk_price, capsys, monkeypatch):
    import sys

    import main
    from stock_agents.db import database

    database.save_dataframe(random_walk_price, "daily_price", "9999")
    monkeypatch.setattr(sys, "argv", ["main.py", "signal", "9999"])
    main.main()
    out = capsys.readouterr().out
    assert out.startswith("大盤：沒有資料")
    assert "\n9999｜" in out
    assert "僅供參考" in out

    monkeypatch.setattr(sys, "argv", ["main.py", "signal", "1234"])
    main.main()
    assert "請先執行 python main.py fetch 1234" in capsys.readouterr().out



# ---------------------------------------------------------------- 不出買點的條件（dots 審查 PR #1 第 1 點）

def test_stale_data_blocks_buy_point(uptrend):
    last = uptrend["date"].iloc[-1]
    fresh = compute_signal("9999", uptrend, cfg={}, today=last + pd.offsets.BDay(1))
    assert fresh.has_buy_point
    stale = compute_signal("9999", uptrend, cfg={}, today=last + pd.offsets.BDay(10))
    assert stale.stance == "bullish"                   # 方向不變
    assert not stale.has_buy_point                     # 但不列買點
    assert any("落後 10 個交易日" in r for r in stale.no_buy_reasons)


def test_illiquid_stock_blocks_buy_point():
    thin = ind(100 * 1.004 ** np.arange(150), volume=200_000)   # 平均 200 張
    s = compute_signal("9999", thin, cfg={})
    assert s.stance == "bullish"
    assert not s.has_buy_point
    assert any("200 張" in r for r in s.no_buy_reasons)


def test_reward_risk_uses_buy_high_after_costs(uptrend):
    from stock_agents.signals.engine import FEE_RATE, TAX_RATE

    s = compute_signal("9999", uptrend, cfg={})
    hi = s.buy_zone[1]
    cost_in = hi * (1 + FEE_RATE)
    expected = (s.sell_zone[0] * (1 - FEE_RATE - TAX_RATE) - cost_in) / (cost_in - s.stop_loss * (1 - FEE_RATE - TAX_RATE))
    assert s.reward_risk == pytest.approx(expected, abs=0.01)
    # 不扣成本、用中價會算得比較樂觀，這裡確認我們用的是較保守的算法
    mid = sum(s.buy_zone) / 2
    assert s.reward_risk < (s.sell_zone[0] - mid) / (mid - s.stop_loss)


def test_reasons_accumulate(downtrend):
    thin = compute_indicators(make_price_df(100 * 0.996 ** np.arange(150), volume=100_000))
    s = compute_signal("9999", thin, cfg={}, today=thin["date"].iloc[-1] + pd.offsets.BDay(8))
    text = "；".join(s.no_buy_reasons)
    for key in ("不是偏多", "長期趨勢轉空", "落後", "太冷門"):
        assert key in text


def test_valid_until_skips_weekend():
    df = ind(100 * 1.004 ** np.arange(150))
    friday = df[df["date"].dt.dayofweek == 4].index[-1]
    s = compute_signal("9999", df.iloc[: friday + 1], cfg={})
    assert pd.Timestamp(s.valid_until).dayofweek == 0   # 週五的訊號對下週一有效


def test_buy_point_text_mentions_gap_rule(uptrend):
    from stock_agents.signals import format_signal_text

    text = format_signal_text(compute_signal("9999", uptrend, cfg={}))
    assert "開盤落在區間內才買" in text and "低於下緣" in text
    assert "這個交易日有效" in text
