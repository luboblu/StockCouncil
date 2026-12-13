"""FinMind API 資料抓取模組

免費資料源，支援日K、月營收、財報、三大法人、融資券。
API 文件: https://finmind.github.io/
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import requests

from stock_agents.config import FINMIND_TOKEN

API_URL = "https://api.finmindtrade.com/api/v4/data"

# dataset 名稱 → 存入 SQLite 的資料表名稱
DATASETS = {
    "TaiwanStockPrice": "daily_price",                        # 日K
    "TaiwanStockMonthRevenue": "month_revenue",               # 月營收
    "TaiwanStockFinancialStatements": "financial_statements", # 綜合損益表
    "TaiwanStockInstitutionalInvestorsBuySell": "institutional_investors",  # 三大法人
    "TaiwanStockMarginPurchaseShortSale": "margin_short",     # 融資融券
    "TaiwanStockPER": "per_pbr",                              # 本益比/股價淨值比/殖利率
    "TaiwanStockDividendResult": "dividend_result",           # 除權息結果（訊號回測計入配息用）
    "TaiwanStockSplitPrice": "split_price",                   # 分割／反分割參考價（回測調整股數用；欄位待用真實資料核對）
    # "TaiwanStockPriceAdj": "daily_price_adj",  # 還原股價需 FinMind 贊助會員，升級後可打開
}


def fetch_dataset(dataset: str, stock_id: str, start_date: str, end_date: str | None = None) -> pd.DataFrame:
    """抓取單一 dataset，回傳 DataFrame（失敗丟 RuntimeError）"""
    params = {
        "dataset": dataset,
        "data_id": stock_id,
        "start_date": start_date,
    }
    if end_date:
        params["end_date"] = end_date
    if FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN

    resp = requests.get(API_URL, params=params, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("status") != 200:
        raise RuntimeError(f"FinMind API 錯誤 ({dataset}): {payload.get('msg')}")
    return pd.DataFrame(payload.get("data", []))


def fetch_all(stock_id: str, years: int = 2) -> dict[str, pd.DataFrame]:
    """抓取一檔股票的完整分析資料包（Phase 1 驗收目標）"""
    start = (dt.date.today() - dt.timedelta(days=365 * years)).isoformat()
    result: dict[str, pd.DataFrame] = {}
    for dataset, table in DATASETS.items():
        try:
            result[table] = fetch_dataset(dataset, stock_id, start)
        except Exception as e:  # 單一 dataset 失敗不中斷其他抓取
            print(f"  ! {dataset} 抓取失敗，略過：{e}")
            result[table] = pd.DataFrame()
    return result


def fetch_benchmark(start_date: str, end_date: str | None = None) -> pd.DataFrame:
    """大盤基準：加權報酬指數（TAIEX 含息，免費層可用）

    回傳欄位統一為 date / close。
    """
    df = fetch_dataset("TaiwanStockTotalReturnIndex", "TAIEX", start_date, end_date)
    if not df.empty:
        df = df.rename(columns={"price": "close"})
    return df


def fetch_stock_name(stock_id: str) -> str:
    """查詢股票中文名稱（查不到回傳空字串）"""
    try:
        df = fetch_dataset("TaiwanStockInfo", stock_id, "2020-01-01")
        if not df.empty and "stock_name" in df.columns:
            return str(df.iloc[0]["stock_name"])
    except Exception:
        pass
    return ""


def fetch_news(stock_id: str, days: int = 14) -> pd.DataFrame:
    """抓取近 N 天個股新聞（給新聞情緒分析師，不落地 DB）"""
    start = (dt.date.today() - dt.timedelta(days=days)).isoformat()
    return fetch_dataset("TaiwanStockNews", stock_id, start)
