"""資料管線：FinMind 抓取 → SQLite → 指標計算 → 分析資料包"""
from __future__ import annotations

import pandas as pd

from stock_agents.config import CONFIG
from stock_agents.data import finmind, indicators
from stock_agents.db import database


def sync_stock(stock_id: str) -> dict[str, int]:
    """抓取一檔股票的全部資料並存入 SQLite，回傳各表筆數"""
    years = CONFIG["data"]["history_years"]
    data = finmind.fetch_all(stock_id, years=years)
    counts = {}
    for table, df in data.items():
        counts[table] = database.save_dataframe(df, table, stock_id)
    return counts


def sync_market() -> int:
    """抓加權報酬指數存入 market_index（stock_id = TAIEX），供大盤濾網與 0050 比較使用"""
    from datetime import date, timedelta

    years = CONFIG["data"]["history_years"]
    start = (date.today() - timedelta(days=365 * years + 120)).isoformat()
    df = finmind.fetch_benchmark(start)
    if df.empty:
        return 0
    df = df[["date", "close"]].copy()
    df["stock_id"] = "TAIEX"
    return database.save_dataframe(df, "market_index", "TAIEX")


def build_analysis_package(stock_id: str) -> dict:
    """組出給 Agent 的分析資料包（Phase 1 驗收：一個指令拉出完整資料包）"""
    price = database.load_dataframe("daily_price", stock_id)
    if price.empty:
        raise RuntimeError(f"{stock_id} 沒有日K資料，請先執行 fetch")

    ind = indicators.compute_indicators(price)
    snapshot = indicators.latest_snapshot(ind)

    # 近 30 個交易日的指標明細（給 LLM 看趨勢）
    cols = ["date", "close", "ma5", "ma20", "ma60", "rsi14", "k", "d",
            "dif", "macd", "macd_hist", "vol_ratio", "bias20"]
    recent = ind.tail(30)[cols].copy()
    recent["date"] = recent["date"].dt.strftime("%Y-%m-%d")

    # 籌碼：近 10 日三大法人合計買賣超（股）
    chips = database.load_dataframe("institutional_investors", stock_id)
    chips_summary = None
    if not chips.empty:
        chips["date"] = pd.to_datetime(chips["date"])
        recent_chips = chips[chips["date"] >= chips["date"].max() - pd.Timedelta(days=14)]
        net = (recent_chips["buy"] - recent_chips["sell"]).groupby(recent_chips["name"]).sum()
        chips_summary = {k: int(v) for k, v in net.items()}

    # 月營收：近 6 個月
    revenue = database.load_dataframe("month_revenue", stock_id)
    revenue_summary = None
    if not revenue.empty:
        rev = revenue.sort_values("date").tail(6)
        revenue_summary = rev[["date", "revenue"]].to_dict("records")

    return {
        "stock_id": stock_id,
        "snapshot": snapshot,
        "recent_indicators": recent.to_dict("records"),
        "chips_10d_net": chips_summary,
        "revenue_6m": revenue_summary,
    }


def build_fundamental_package(stock_id: str) -> dict:
    """基本面資料包：月營收 YoY/MoM、EPS 趨勢、本益比/淨值比（數字先算好）"""
    result: dict = {"stock_id": stock_id}

    # 月營收：近 12 個月 + YoY / MoM（YoY 由 FinMind 原始欄位或自行計算）
    revenue = database.load_dataframe("month_revenue", stock_id)
    if not revenue.empty:
        rev = revenue.sort_values("date").copy()
        rev["mom_pct"] = (rev["revenue"].pct_change() * 100).round(2)
        rev["yoy_pct"] = (rev["revenue"].pct_change(12) * 100).round(2)
        result["revenue_12m"] = rev.tail(12)[["date", "revenue", "mom_pct", "yoy_pct"]].to_dict("records")

    # EPS：從綜合損益表抽出近 8 季
    fin = database.load_dataframe("financial_statements", stock_id)
    if not fin.empty:
        eps = fin[fin["type"] == "EPS"].sort_values("date").tail(8)
        result["eps_8q"] = eps[["date", "value"]].to_dict("records")

    # 估值：近 60 個交易日 PER/PBR/殖利率（最新值 + 區間）
    per = database.load_dataframe("per_pbr", stock_id)
    if not per.empty:
        per = per.sort_values("date").tail(60)
        last = per.iloc[-1]
        result["valuation"] = {
            "date": str(last["date"]),
            "per": float(last["PER"]),
            "pbr": float(last["PBR"]),
            "dividend_yield": float(last["dividend_yield"]),
            "per_60d_min": float(per["PER"].min()),
            "per_60d_max": float(per["PER"].max()),
        }
    return result


def build_chips_package(stock_id: str) -> dict:
    """籌碼面資料包：三大法人日別買賣超、融資融券趨勢（數字先算好）"""
    result: dict = {"stock_id": stock_id}

    chips = database.load_dataframe("institutional_investors", stock_id)
    if not chips.empty:
        chips["date"] = pd.to_datetime(chips["date"])
        chips["net"] = chips["buy"] - chips["sell"]
        pivot = chips.pivot_table(index="date", columns="name", values="net", aggfunc="sum").tail(20)
        pivot.index = pivot.index.strftime("%Y-%m-%d")
        result["institutional_daily_net_20d"] = {
            str(d): {k: int(v) for k, v in row.items() if pd.notna(v)}
            for d, row in pivot.iterrows()
        }
        # 各法人 5/20 日累計
        recent = chips[chips["date"] >= chips["date"].max() - pd.Timedelta(days=30)]
        cum = {}
        for name, grp in recent.groupby("name"):
            grp = grp.sort_values("date")
            cum[name] = {"net_5d": int(grp.tail(5)["net"].sum()), "net_20d": int(grp.tail(20)["net"].sum())}
        result["institutional_cumulative"] = cum

    margin = database.load_dataframe("margin_short", stock_id)
    if not margin.empty:
        m = margin.sort_values("date").tail(20)
        result["margin_20d"] = m[[
            "date", "MarginPurchaseTodayBalance", "ShortSaleTodayBalance"
        ]].rename(columns={
            "MarginPurchaseTodayBalance": "margin_balance",
            "ShortSaleTodayBalance": "short_balance",
        }).to_dict("records")
    return result
