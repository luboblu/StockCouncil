"""技術指標計算（純 pandas，不靠 LLM 算數字）

輸入 FinMind TaiwanStockPrice 的 DataFrame，輸出加上指標欄位的 DataFrame。
"""
from __future__ import annotations

import pandas as pd

OHLC = ("open", "max", "min", "close")


def valid_bars(price_df: pd.DataFrame) -> pd.DataFrame:
    """去掉沒有有效報價的列：開高低收有任何一個是 0、負數或空值

    FinMind 遇到整天沒成交的日子可能給一列 0 的報價。這種日子不能當成「以 0 元成交」，
    要和停牌一樣當成沒有 K 線（dots 在 Slack 12/26 第 6 點）。
    """
    if price_df is None or price_df.empty:
        return price_df
    ok = pd.Series(True, index=price_df.index)
    for c in OHLC:
        v = pd.to_numeric(price_df[c], errors="coerce")
        ok &= v.notna() & (v > 0)
    return price_df[ok]


def compute_indicators(price_df: pd.DataFrame) -> pd.DataFrame:
    """計算 MA / RSI / KD / MACD / 量能指標

    price_df 欄位（FinMind 格式）: date, open, max, min, close, Trading_Volume ...
    """
    df = valid_bars(price_df).copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    close = df["close"]
    high = df["max"]
    low = df["min"]

    # 移動平均
    for n in (5, 10, 20, 60):
        df[f"ma{n}"] = close.rolling(n).mean().round(2)

    # RSI(14) — Wilder 平滑
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss
    df["rsi14"] = (100 - 100 / (1 + rs)).round(2)

    # KD(9,3,3)
    low9 = low.rolling(9).min()
    high9 = high.rolling(9).max()
    rsv = (close - low9) / (high9 - low9) * 100
    k = rsv.ewm(alpha=1 / 3, adjust=False).mean()
    d = k.ewm(alpha=1 / 3, adjust=False).mean()
    df["k"] = k.round(2)
    df["d"] = d.round(2)

    # MACD(12,26,9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    macd = dif.ewm(span=9, adjust=False).mean()
    df["dif"] = dif.round(3)
    df["macd"] = macd.round(3)
    df["macd_hist"] = (dif - macd).round(3)

    # 量能：5日/20日均量與量比
    vol = df["Trading_Volume"]
    df["vol_ma5"] = vol.rolling(5).mean().round(0)
    df["vol_ma20"] = vol.rolling(20).mean().round(0)
    df["vol_ratio"] = (vol / df["vol_ma20"]).round(2)

    # ATR(14)：平均每日真實波動（Wilder 平滑），訊號引擎用來決定區間寬度與停損緩衝
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    df["atr14"] = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().round(3)

    # 乖離率（相對 20MA）
    df["bias20"] = ((close - df["ma20"]) / df["ma20"] * 100).round(2)

    return df


def latest_snapshot(ind_df: pd.DataFrame) -> dict:
    """取出最新一日的指標摘要 + 關鍵價位，供 LLM 解讀"""
    last = ind_df.iloc[-1]
    recent20 = ind_df.tail(20)
    recent60 = ind_df.tail(60)
    prev_close = float(ind_df.iloc[-2]["close"]) if len(ind_df) > 1 else None

    def f(v):
        return None if pd.isna(v) else float(v)

    return {
        "date": str(last["date"].date()),
        "close": f(last["close"]),
        "prev_close": prev_close,
        "change_pct": round((float(last["close"]) / prev_close - 1) * 100, 2) if prev_close else None,
        "ma5": f(last["ma5"]),
        "ma10": f(last["ma10"]),
        "ma20": f(last["ma20"]),
        "ma60": f(last["ma60"]),
        "rsi14": f(last["rsi14"]),
        "k": f(last["k"]),
        "d": f(last["d"]),
        "dif": f(last["dif"]),
        "macd": f(last["macd"]),
        "macd_hist": f(last["macd_hist"]),
        "vol_ratio": f(last["vol_ratio"]),
        "bias20": f(last["bias20"]),
        "high_20d": f(recent20["max"].max()),
        "low_20d": f(recent20["min"].min()),
        "high_60d": f(recent60["max"].max()),
        "low_60d": f(recent60["min"].min()),
    }
