"""共用測試夾具：離線假資料，不需網路、不需 API 金鑰"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_price_df(closes, start="2024-01-02", stock_id="9999", spread=0.01, volume=1_000_000) -> pd.DataFrame:
    """依收盤價序列做出 FinMind TaiwanStockPrice 格式的日K

    open = 前一日收盤；max/min = 收盤上下 spread 比例（並涵蓋 open）。
    """
    closes = np.asarray(closes, dtype=float)
    dates = pd.bdate_range(start=start, periods=len(closes))
    opens = np.concatenate([[closes[0]], closes[:-1]])
    highs = np.maximum(opens, closes) * (1 + spread)
    lows = np.minimum(opens, closes) * (1 - spread)
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "stock_id": stock_id,
        "Trading_Volume": volume,
        "Trading_money": (closes * volume).astype(int),
        "open": opens.round(2),
        "max": highs.round(2),
        "min": lows.round(2),
        "close": closes.round(2),
        "spread": 0.0,
        "Trading_turnover": 1000,
    })


@pytest.fixture(autouse=True)
def plain_calendar():
    """預設日曆：2020–2030 只有週末休市；要測國定假日的測試自己再 set_override"""
    from stock_agents import trading_calendar

    trading_calendar.set_override({y: [] for y in range(2020, 2031)})
    yield
    trading_calendar.set_override(None)


@pytest.fixture
def random_walk_price() -> pd.DataFrame:
    """固定亂數種子的 300 日隨機漫步，可重現"""
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0005, 0.015, 300)
    closes = 100 * np.cumprod(1 + rets)
    return make_price_df(closes)


@pytest.fixture
def up_then_down_price() -> pd.DataFrame:
    """先盤整、再上漲、再下跌：保證出現均線黃金交叉與死亡交叉"""
    flat = np.full(80, 100.0)
    up = np.linspace(100, 140, 60)
    down = np.linspace(140, 105, 60)
    return make_price_df(np.concatenate([flat, up, down]))


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    """把 SQLite 指到暫存檔，避免動到真的 data/stock.db"""
    from stock_agents.db import database

    path = tmp_path / "test.db"
    monkeypatch.setattr(database, "DB_PATH", path)
    return path
