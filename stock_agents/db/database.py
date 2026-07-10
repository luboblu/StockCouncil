"""SQLite 儲存層：原始資料、指標、Agent 分析結果（決策可追溯）"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

import pandas as pd

from stock_agents.config import DB_PATH


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS agent_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            stock_id TEXT NOT NULL,
            agent TEXT NOT NULL,
            model TEXT NOT NULL,
            report_json TEXT NOT NULL
        )"""
    )
    return conn


def save_dataframe(df: pd.DataFrame, table: str, stock_id: str) -> int:
    """以 stock_id 覆蓋式寫入資料表，回傳筆數"""
    if df.empty:
        return 0
    conn = get_conn()
    try:
        # 刪除該股票舊資料再寫入（避免重複）
        existing = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        if existing and "stock_id" in df.columns:
            conn.execute(f"DELETE FROM {table} WHERE stock_id=?", (stock_id,))
            conn.commit()
        df.to_sql(table, conn, if_exists="append", index=False)
        return len(df)
    finally:
        conn.close()


def load_dataframe(table: str, stock_id: str) -> pd.DataFrame:
    conn = get_conn()
    try:
        return pd.read_sql(f"SELECT * FROM {table} WHERE stock_id=?", conn, params=(stock_id,))
    finally:
        conn.close()


def save_agent_report(stock_id: str, agent: str, model: str, report: dict) -> None:
    conn = get_conn()
    try:
        conn.execute(
            "INSERT INTO agent_reports (created_at, stock_id, agent, model, report_json) VALUES (?,?,?,?,?)",
            (
                datetime.now(timezone.utc).isoformat(),
                stock_id,
                agent,
                model,
                json.dumps(report, ensure_ascii=False),
            ),
        )
        conn.commit()
    finally:
        conn.close()
