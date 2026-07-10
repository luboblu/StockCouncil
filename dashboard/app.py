"""StockCouncil Streamlit 儀表板

啟動：streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stock_agents.db import database  # noqa: E402

st.set_page_config(page_title="StockCouncil", page_icon="📊", layout="wide")
st.title("📊 StockCouncil — 多 Agent 台股決策系統")


def load_table(sql: str, params=()) -> pd.DataFrame:
    conn = database.get_conn()
    try:
        return pd.read_sql(sql, conn, params=params)
    except Exception:
        return pd.DataFrame()
    finally:
        conn.close()


tab_paper, tab_decisions, tab_reports = st.tabs(["💰 模擬帳戶", "🧠 決策鏈", "📝 Agent 報告"])

# ---------- 模擬帳戶 ----------
with tab_paper:
    from stock_agents.execution import paper_trading

    s = paper_trading.status()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("初始資金", f"{s['initial_capital']:,.0f}")
    c2.metric("目前權益", f"{s['equity']:,.0f}", f"{s['return_pct']:+.2f}%")
    c3.metric("現金", f"{s['cash']:,.0f}")
    c4.metric("持倉檔數", len(s["positions"]))

    curve = s["equity_curve"]
    if not curve.empty:
        st.subheader("權益曲線")
        st.line_chart(curve.set_index("date")["equity"])

    if s["positions"]:
        st.subheader("持倉明細")
        for p in s["positions"]:
            st.text(p)

    trades = s["trades"]
    if not trades.empty:
        st.subheader("交易紀錄")
        st.dataframe(trades, width="stretch")

# ---------- 決策鏈 ----------
with tab_decisions:
    decisions = load_table("SELECT * FROM decisions ORDER BY created_at DESC")
    if decisions.empty:
        st.info("尚無決策紀錄，先執行 python main.py council 2330")
    else:
        st.dataframe(
            decisions[["created_at", "stock_id", "action", "verdict"]],
            width="stretch",
        )
        st.subheader("決策鏈詳情（為什麼買/不買）")
        options = [
            f"#{row['id']} {row['created_at'][:16]} {row['stock_id']} → {row['action']}/{row['verdict']}"
            for _, row in decisions.iterrows()
        ]
        pick = st.selectbox("選擇一筆決策", options)
        idx = options.index(pick)
        chain = json.loads(decisions.iloc[idx]["chain_json"])

        st.markdown("#### 四位分析師")
        cols = st.columns(4)
        for col, (name, rep) in zip(cols, chain["reports"].items()):
            with col:
                if rep:
                    st.metric(name, f"{rep['score']:+d}", f"conf {rep['confidence']:.2f}")
                    st.caption(rep["summary"])
                else:
                    st.metric(name, "N/A")

        st.markdown("#### 預測")
        pred = chain["prediction"]
        st.write(f"方向 **{pred['direction']}**、預期 {pred['expected_move_pct']:+.1f}%、"
                 f"信心 {pred['confidence']:.2f}（{pred['timeframe']}）")
        st.caption(pred["rationale"])

        st.markdown("#### 多空辯論")
        for t in chain["debate"]:
            side = "🐂 多方" if t["side"] == "bull" else "🐻 空方"
            with st.expander(f"第{t['round']}輪 {side}"):
                for p in t["points"]:
                    st.write(f"- {p}")
                st.info(f"反駁：{t['rebuttal']}")

        st.markdown("#### 經理決策與風控")
        d, r = chain["decision"], chain["risk"]
        st.write(f"**{d['action'].upper()}**（conviction {d['conviction']:.2f}）"
                 f"　進場 {d['entry_price']}　停損 {d['stop_loss']}　停利 {d['take_profit']}")
        st.caption(d["reasoning"])
        st.write(f"風控裁定：**{r['verdict'].upper()}**"
                 + (f"，核准 {r['shares']:,} 股（市值 {r['position_value']:,.0f}）" if r["shares"] else ""))
        for reason in r["reasons"]:
            st.write(f"- {reason}")

# ---------- Agent 報告 ----------
with tab_reports:
    reports = load_table(
        "SELECT created_at, stock_id, agent, model, report_json FROM agent_reports ORDER BY created_at DESC LIMIT 200"
    )
    if reports.empty:
        st.info("尚無 Agent 報告")
    else:
        agent_filter = st.multiselect("篩選 Agent", sorted(reports["agent"].unique()))
        view = reports[reports["agent"].isin(agent_filter)] if agent_filter else reports
        st.dataframe(view[["created_at", "stock_id", "agent", "model"]], width="stretch")
        with st.expander("最新一筆報告 JSON"):
            st.json(json.loads(view.iloc[0]["report_json"]))
