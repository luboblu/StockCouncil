"""SQLite 儲存：寫入、讀回、同股覆蓋、Agent 報告（全部寫到暫存檔）"""
import json
import sqlite3

from stock_agents.db import database


def test_save_and_load_roundtrip(temp_db, random_walk_price):
    n = database.save_dataframe(random_walk_price, "price", "9999")
    assert n == len(random_walk_price)
    back = database.load_dataframe("price", "9999")
    assert len(back) == n
    assert list(back["close"]) == list(random_walk_price["close"])


def test_save_replaces_same_stock(temp_db, random_walk_price):
    database.save_dataframe(random_walk_price, "price", "9999")
    database.save_dataframe(random_walk_price.iloc[:10], "price", "9999")
    assert len(database.load_dataframe("price", "9999")) == 10


def test_empty_dataframe_writes_nothing(temp_db, random_walk_price):
    assert database.save_dataframe(random_walk_price.iloc[0:0], "price", "9999") == 0


def test_agent_report_keeps_chinese(temp_db):
    database.save_agent_report("2330", "technical", "fake-model", {"summary": "偏多"})
    conn = sqlite3.connect(temp_db)
    row = conn.execute("SELECT stock_id, agent, report_json FROM agent_reports").fetchone()
    conn.close()
    assert row[0] == "2330"
    assert json.loads(row[2])["summary"] == "偏多"
    assert "偏多" in row[2]  # ensure_ascii=False
