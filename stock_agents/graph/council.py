"""多 Agent 協作流程（Phase 3）

流程固定為 DAG：
  [技術面 | 基本面 | 籌碼面 | 新聞情緒]（平行）
        → 預測 Agent → 多空辯論 → 投資組合經理 → 風控（否決權）

每一步輸出都寫入 DB（agent_reports / decisions），決策可完整追溯。
"""
from __future__ import annotations

import json
import sqlite3
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from stock_agents.agents import chips, debate, fundamental, portfolio_manager, predictor, risk, sentiment, technical
from stock_agents.data import pipeline
from stock_agents.db import database


def _ensure_decisions_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            stock_id TEXT NOT NULL,
            action TEXT NOT NULL,
            verdict TEXT NOT NULL,
            chain_json TEXT NOT NULL
        )"""
    )


def run_council(stock_id: str, progress=print) -> dict:
    """對一檔股票跑完整決策流程，回傳決策鏈 dict"""
    progress(f"[council] {stock_id} 準備分析資料包...")
    tech_pkg = pipeline.build_analysis_package(stock_id)
    fund_pkg = pipeline.build_fundamental_package(stock_id)
    chip_pkg = pipeline.build_chips_package(stock_id)

    # --- 四位分析師平行執行 ---
    progress("[council] 四位分析師平行分析中...")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            "technical": pool.submit(technical.analyze, tech_pkg),
            "fundamental": pool.submit(fundamental.analyze, fund_pkg),
            "chips": pool.submit(chips.analyze, chip_pkg),
            "sentiment": pool.submit(sentiment.analyze, stock_id),
        }
        reports = {}
        for name, fut in futures.items():
            try:
                reports[name] = fut.result()
                progress(f"  ✓ {name}: score={reports[name].score:+d} conf={reports[name].confidence:.2f}")
            except Exception:
                progress(f"  ✗ {name} 失敗:\n{traceback.format_exc()}")
                reports[name] = None

    if all(r is None for r in reports.values()):
        raise RuntimeError("四位分析師全部失敗，中止流程")

    # --- 預測 ---
    progress("[council] 預測 Agent 綜合判斷...")
    prediction = predictor.predict(stock_id, reports)
    progress(f"  ✓ 方向={prediction.direction} 預期={prediction.expected_move_pct:+.1f}% conf={prediction.confidence:.2f}")

    # --- 多空辯論 ---
    progress("[council] 多空辯論中...")
    transcript = debate.run_debate(stock_id, reports, prediction)
    progress(f"  ✓ 辯論 {len(transcript)} 次發言")

    # --- 投資組合經理 ---
    progress("[council] 投資組合經理裁決...")
    decision = portfolio_manager.decide(stock_id, reports, prediction, transcript)
    progress(f"  ✓ 決策={decision.action} conviction={decision.conviction:.2f}")

    # --- 風控（否決權，純程式）---
    risk_result = risk.check(decision)
    progress(f"  ✓ 風控={risk_result.verdict}")

    chain = {
        "stock_id": stock_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "reports": {k: (v.model_dump() if v is not None else None) for k, v in reports.items()},
        "prediction": prediction.model_dump(),
        "debate": transcript,
        "decision": decision.model_dump(),
        "risk": risk_result.to_dict(),
    }

    conn = database.get_conn()
    try:
        _ensure_decisions_table(conn)
        conn.execute(
            "INSERT INTO decisions (created_at, stock_id, action, verdict, chain_json) VALUES (?,?,?,?,?)",
            (chain["created_at"], stock_id, decision.action, risk_result.verdict,
             json.dumps(chain, ensure_ascii=False)),
        )
        conn.commit()
    finally:
        conn.close()

    return chain
