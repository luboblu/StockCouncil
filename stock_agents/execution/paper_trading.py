"""模擬交易（Phase 5）—— 虛擬帳戶跑真實決策流程

每日流程（paper run）：
  1. 更新 watchlist 資料
  2. 檢查既有持倉的停損/停利（用最新日K高低價）
  3. 對每檔股票跑 council，buy+風控核准 → 開虛擬倉；sell → 平倉
  4. 記錄權益快照，推播 Telegram

成交假設：以最新收盤價成交（實際下單會是隔日開盤，誤差記錄於報告中）。
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from stock_agents.backtest.engine import FEE_RATE, TAX_RATE, _position_size
from stock_agents.config import CONFIG
from stock_agents.db import database


# ---------- DB schema ----------

def _ensure_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS paper_account (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            cash REAL NOT NULL,
            initial_capital REAL NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS paper_positions (
            stock_id TEXT PRIMARY KEY,
            shares INTEGER NOT NULL,
            avg_cost REAL NOT NULL,
            stop_loss REAL,
            take_profit REAL,
            opened_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS paper_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            executed_at TEXT NOT NULL,
            stock_id TEXT NOT NULL,
            action TEXT NOT NULL,
            shares INTEGER NOT NULL,
            price REAL NOT NULL,
            amount REAL NOT NULL,
            pnl REAL,
            reason TEXT
        );
        CREATE TABLE IF NOT EXISTS paper_equity (
            date TEXT PRIMARY KEY,
            equity REAL NOT NULL,
            cash REAL NOT NULL
        );
        """
    )


def _get_account(conn: sqlite3.Connection) -> dict:
    row = conn.execute("SELECT cash, initial_capital FROM paper_account WHERE id=1").fetchone()
    if row is None:
        capital = float(CONFIG["risk"]["total_capital"])
        conn.execute(
            "INSERT INTO paper_account (id, cash, initial_capital, updated_at) VALUES (1,?,?,?)",
            (capital, capital, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
        return {"cash": capital, "initial_capital": capital}
    return {"cash": row[0], "initial_capital": row[1]}


def _set_cash(conn: sqlite3.Connection, cash: float) -> None:
    conn.execute(
        "UPDATE paper_account SET cash=?, updated_at=? WHERE id=1",
        (cash, datetime.now(timezone.utc).isoformat()),
    )


def _latest_bar(stock_id: str) -> dict | None:
    price = database.load_dataframe("daily_price", stock_id)
    if price.empty:
        return None
    last = price.sort_values("date").iloc[-1]
    return {
        "date": str(last["date"]),
        "open": float(last["open"]),
        "high": float(last["max"]),
        "low": float(last["min"]),
        "close": float(last["close"]),
    }


# ---------- 交易動作 ----------

@dataclass
class RunReport:
    """一次 paper run 的執行摘要（給 CLI 輸出與 Telegram 推播）"""
    date: str = ""
    actions: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    equity: float = 0.0
    cash: float = 0.0
    positions: list[str] = field(default_factory=list)

    def to_message(self) -> str:
        lines = [f"📊 StockCouncil 模擬交易日報 {self.date}"]
        if self.actions:
            lines.append("\n▶ 執行動作：")
            lines += [f"  {a}" for a in self.actions]
        else:
            lines.append("\n▶ 今日無交易動作")
        if self.decisions:
            lines.append("\n🧠 決策摘要：")
            lines += [f"  {d}" for d in self.decisions]
        lines.append(f"\n💰 權益 {self.equity:,.0f}（現金 {self.cash:,.0f}）")
        if self.positions:
            lines.append("📦 持倉：")
            lines += [f"  {p}" for p in self.positions]
        return "\n".join(lines)


def _close_position(conn: sqlite3.Connection, stock_id: str, price: float, reason: str) -> float:
    """平倉並回傳實現損益"""
    pos = conn.execute(
        "SELECT shares, avg_cost FROM paper_positions WHERE stock_id=?", (stock_id,)
    ).fetchone()
    if pos is None:
        return 0.0
    shares, avg_cost = pos
    proceeds = shares * price * (1 - FEE_RATE - TAX_RATE)
    cost = shares * avg_cost  # avg_cost 已含買進手續費
    pnl = proceeds - cost
    acct = _get_account(conn)
    _set_cash(conn, acct["cash"] + proceeds)
    conn.execute("DELETE FROM paper_positions WHERE stock_id=?", (stock_id,))
    conn.execute(
        "INSERT INTO paper_trades (executed_at, stock_id, action, shares, price, amount, pnl, reason) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (datetime.now(timezone.utc).isoformat(), stock_id, "sell", shares, price, proceeds, pnl, reason),
    )
    conn.commit()
    return pnl


def _open_position(conn: sqlite3.Connection, stock_id: str, price: float,
                   stop: float | None, tp: float | None, equity: float) -> int:
    """依風險公式開倉，回傳股數（0 = 資金不足或風控不過）"""
    shares = _position_size(equity, price, stop or price * 0.9)
    cost = shares * price * (1 + FEE_RATE)
    acct = _get_account(conn)
    if shares <= 0 or cost > acct["cash"]:
        return 0
    _set_cash(conn, acct["cash"] - cost)
    conn.execute(
        "INSERT INTO paper_positions (stock_id, shares, avg_cost, stop_loss, take_profit, opened_at) "
        "VALUES (?,?,?,?,?,?)",
        (stock_id, shares, cost / shares, stop, tp, datetime.now(timezone.utc).isoformat()),
    )
    conn.execute(
        "INSERT INTO paper_trades (executed_at, stock_id, action, shares, price, amount, reason) "
        "VALUES (?,?,?,?,?,?,?)",
        (datetime.now(timezone.utc).isoformat(), stock_id, "buy", shares, price, cost, "council"),
    )
    conn.commit()
    return shares


def _mark_to_market(conn: sqlite3.Connection) -> tuple[float, float, list[str]]:
    """回傳 (權益, 現金, 持倉描述)"""
    acct = _get_account(conn)
    equity = acct["cash"]
    descriptions = []
    for stock_id, shares, avg_cost, stop, tp in conn.execute(
        "SELECT stock_id, shares, avg_cost, stop_loss, take_profit FROM paper_positions"
    ).fetchall():
        bar = _latest_bar(stock_id)
        px = bar["close"] if bar else avg_cost
        equity += shares * px
        unreal = (px - avg_cost) * shares
        descriptions.append(
            f"{stock_id} {shares:,}股 成本{avg_cost:.1f} 現價{px:.1f} 未實現{unreal:+,.0f}（停損{stop} 停利{tp}）"
        )
    return equity, acct["cash"], descriptions


# ---------- 主流程 ----------

def run_daily(stock_ids: list[str], progress=print) -> RunReport:
    """一次完整的模擬交易循環"""
    from stock_agents.data import pipeline
    from stock_agents.graph import council

    conn = database.get_conn()
    _ensure_tables(conn)
    report = RunReport(date=datetime.now().strftime("%Y-%m-%d"))

    # 1. 更新資料
    for sid in stock_ids:
        try:
            progress(f"[paper] 更新 {sid} 資料...")
            pipeline.sync_stock(sid)
        except Exception as e:
            progress(f"  ! {sid} 資料更新失敗：{e}")

    # 2. 停損/停利檢查（先於新決策）
    held = [r[0] for r in conn.execute("SELECT stock_id FROM paper_positions").fetchall()]
    for sid in held:
        bar = _latest_bar(sid)
        if bar is None:
            continue
        pos = conn.execute(
            "SELECT stop_loss, take_profit FROM paper_positions WHERE stock_id=?", (sid,)
        ).fetchone()
        stop, tp = pos
        if stop is not None and bar["low"] <= stop:
            pnl = _close_position(conn, sid, min(stop, bar["open"]), "stop_loss")
            report.actions.append(f"🛑 {sid} 觸發停損出場，損益 {pnl:+,.0f}")
        elif tp is not None and bar["high"] >= tp:
            pnl = _close_position(conn, sid, max(tp, bar["open"]), "take_profit")
            report.actions.append(f"🎯 {sid} 觸發停利出場，損益 {pnl:+,.0f}")

    # 3. 逐檔跑 council
    for sid in stock_ids:
        try:
            chain = council.run_council(sid, progress=progress)
        except Exception as e:
            progress(f"  ! {sid} council 失敗：{e}")
            report.decisions.append(f"{sid}: 流程失敗（{e}）")
            continue

        decision = chain["decision"]
        verdict = chain["risk"]["verdict"]
        action = decision["action"]
        holding = conn.execute(
            "SELECT 1 FROM paper_positions WHERE stock_id=?", (sid,)
        ).fetchone() is not None
        bar = _latest_bar(sid)
        report.decisions.append(
            f"{sid}: {action.upper()} (conviction {decision['conviction']:.2f}, 風控 {verdict})"
        )

        if action == "buy" and verdict in ("approved", "reduced") and not holding and bar:
            equity, _, _ = _mark_to_market(conn)
            shares = _open_position(
                conn, sid, bar["close"], decision["stop_loss"], decision["take_profit"], equity
            )
            if shares > 0:
                report.actions.append(
                    f"✅ 買進 {sid} {shares:,}股 @{bar['close']:.1f}"
                    f"（停損 {decision['stop_loss']} 停利 {decision['take_profit']}）"
                )
            else:
                report.actions.append(f"⚠️ {sid} buy 訊號但資金/部位不足，未成交")
        elif action == "sell" and holding and bar:
            pnl = _close_position(conn, sid, bar["close"], "council_sell")
            report.actions.append(f"💼 {sid} 依決策賣出 @{bar['close']:.1f}，損益 {pnl:+,.0f}")

    # 4. 權益快照
    equity, cash, positions = _mark_to_market(conn)
    report.equity, report.cash, report.positions = equity, cash, positions
    conn.execute(
        "INSERT OR REPLACE INTO paper_equity (date, equity, cash) VALUES (?,?,?)",
        (report.date, equity, cash),
    )
    conn.commit()
    conn.close()
    return report


def status() -> dict:
    """帳戶現況（給 CLI / dashboard）"""
    conn = database.get_conn()
    _ensure_tables(conn)
    acct = _get_account(conn)
    equity, cash, positions = _mark_to_market(conn)
    trades = pd.read_sql("SELECT * FROM paper_trades ORDER BY executed_at DESC", conn)
    equity_curve = pd.read_sql("SELECT * FROM paper_equity ORDER BY date", conn)
    conn.close()
    return {
        "initial_capital": acct["initial_capital"],
        "cash": cash,
        "equity": equity,
        "return_pct": (equity / acct["initial_capital"] - 1) * 100,
        "positions": positions,
        "trades": trades,
        "equity_curve": equity_curve,
    }
