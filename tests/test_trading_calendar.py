"""交易日曆與報酬風險比門檻（dots 在 #14 的合併後審查）"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from stock_agents import trading_calendar as cal
from stock_agents.data.indicators import compute_indicators
from stock_agents.signals.engine import FEE_RATE, TAX_RATE, compute_signal, format_signal_text, reward_risk_ok
from tests.conftest import make_price_df

XMAS = {2026: ["2026-12-25"], 2027: ["2027-01-01"]}


def uptrend_until(last_day: str, n: int = 150) -> pd.DataFrame:
    dates = pd.bdate_range(end=last_day, periods=n)
    df = make_price_df(100 * 1.004 ** np.arange(n))
    df["date"] = dates.strftime("%Y-%m-%d")
    out = compute_indicators(df)
    out["date"] = pd.to_datetime(out["date"])
    return out


def test_next_trading_day_skips_exchange_holiday():
    cal.set_override(XMAS)
    assert cal.next_trading_day("2026-12-24") == date(2026, 12, 28)
    assert cal.is_trading_day("2026-12-25") is False
    assert cal.is_trading_day("2026-12-26") is False       # 週六


def test_unknown_year_is_none_not_weekday():
    cal.set_override({2026: []})
    assert cal.next_trading_day("2026-12-31") is None      # 2027 沒有日曆
    assert cal.trading_days_between("2026-12-30", "2027-01-04") is None
    assert cal.is_trading_day("2027-01-04") is None


def test_signal_valid_until_uses_calendar():
    cal.set_override(XMAS)
    s = compute_signal("9999", uptrend_until("2026-12-24"), cfg={})
    assert s.valid_until == "2026-12-28"


def test_signal_valid_until_unconfirmed_without_calendar():
    cal.set_override({})
    s = compute_signal("9999", uptrend_until("2026-12-24"), cfg={})
    assert s.valid_until is None
    assert s.has_buy_point                     # 沒有日曆不影響方向和價位
    text = format_signal_text(s)
    assert "日期未確認" in text
    assert "None" not in text


def test_stale_days_count_trading_days_not_weekdays():
    cal.set_override(XMAS)
    df = uptrend_until("2026-12-24")
    # 12/24 的資料、12/28 產報：中間 12/25 休市，只落後 1 個交易日
    s = compute_signal("9999", df, cfg={"max_stale_days": 1}, today="2026-12-28")
    assert not any("落後" in r for r in s.no_buy_reasons)
    s = compute_signal("9999", df, cfg={"max_stale_days": 1}, today="2026-12-30")
    assert any("落後 3 個交易日" in r for r in s.no_buy_reasons)


def test_stale_days_say_weekdays_when_calendar_missing():
    cal.set_override({})
    s = compute_signal("9999", uptrend_until("2026-12-24"), cfg={"max_stale_days": 1}, today="2026-12-30")
    assert any("個平日（休市日曆未確認）" in r for r in s.no_buy_reasons)


def test_parse_twse_formats_and_trading_rows():
    payload = {"stat": "ok", "data": [
        ["2026-01-01", "中華民國開國紀念日", "依規定放假1日"],
        ["115/02/13", "農曆春節前最後交易日", ""],          # 有開盤，不能當休市
        ["115/02/16", "農曆除夕", "放假"],
        ["2026-02-14", "調整放假", "週六"],                 # 週末本來就休市，不用存
        ["2026-02-23", "開始交易日", ""],
        ["", "", ""],
    ]}
    assert cal.parse_twse(payload) == {date(2026, 1, 1), date(2026, 2, 16)}


def test_save_and_load_roundtrip(tmp_path, monkeypatch):
    cal.set_override(None)
    f = tmp_path / "hol.json"
    monkeypatch.setattr(cal, "holiday_path", lambda: f)
    assert cal.known_years() == []
    cal.save_year(2026, {date(2026, 12, 25)})
    assert json.loads(f.read_text(encoding="utf-8"))["years"]["2026"] == ["2026-12-25"]
    assert cal.next_trading_day("2026-12-24") == date(2026, 12, 28)


def test_ensure_years_reports_failure(tmp_path, monkeypatch):
    cal.set_override(None)
    monkeypatch.setattr(cal, "holiday_path", lambda: tmp_path / "hol.json")

    def boom(year, timeout=15):
        raise ConnectionError("連不到")

    monkeypatch.setattr(cal, "fetch_year", boom)
    msgs = cal.ensure_years([2026])
    assert "未確認" in msgs[0]
    assert cal.known_years() == []


def test_reward_risk_threshold_uses_raw_value():
    assert not reward_risk_ok(1.496, 1.5)      # 顯示成 1.50，但沒達門檻
    assert reward_risk_ok(1.5, 1.5)
    assert not reward_risk_ok(None, 1.5)


def test_reward_risk_boundary_in_signal():
    df = uptrend_until("2025-06-30")
    s = compute_signal("9999", df, cfg={})
    hi = s.buy_zone[1]
    cost_in = hi * (1 + FEE_RATE)
    raw = (s.sell_zone[0] * (1 - FEE_RATE - TAX_RATE) - cost_in) / (cost_in - s.stop_loss * (1 - FEE_RATE - TAX_RATE))
    at = compute_signal("9999", df, cfg={"min_reward_risk": raw})
    assert at.has_buy_point                                 # 剛好等於門檻：通過
    above = compute_signal("9999", df, cfg={"min_reward_risk": raw + 1e-6})
    assert not above.has_buy_point                          # 差一點點也不通過
    assert any(f"約 {raw:.2f}" in r for r in above.no_buy_reasons)
