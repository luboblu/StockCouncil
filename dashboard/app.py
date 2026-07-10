"""StockCouncil Streamlit 儀表板

啟動：streamlit run dashboard/app.py
主頁為個股分析：輸入任意台股代號 → K線 + AI 評分 + 買進建議 + 短期方向預測
"""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stock_agents.db import database  # noqa: E402

st.set_page_config(page_title="StockCouncil", page_icon="📊", layout="wide")

st.markdown("""
<style>
.big-price { font-size: 3rem; font-weight: 700; line-height: 1.1; }
.price-up { color: #ff4b4b; }
.price-down { color: #2ecc71; }
.price-flat { color: #aaaaaa; }
.score-card { background: #1c1f26; border-radius: 12px; padding: 14px 10px; text-align: center; }
.score-card .label { color: #9aa0a6; font-size: 0.9rem; }
.score-card .value { font-size: 1.8rem; font-weight: 700; }
.composite { background: #f5a623; color: #111; border-radius: 14px; padding: 16px 8px; text-align: center; }
.composite .value { font-size: 2.6rem; font-weight: 800; line-height: 1; }
.composite .label { font-size: 0.85rem; }
.summary-box { background: #1c1f26; border-radius: 12px; padding: 16px 18px; line-height: 1.7; }
.advice-box { background: #26201c; border-radius: 12px; padding: 18px; }
.advice-box .num { font-size: 2rem; font-weight: 700; }
.direction-box { background: #1c1f26; border: 1px solid #3a3f4a; border-radius: 12px; padding: 18px; }
</style>
""", unsafe_allow_html=True)


# ---------- 資料存取 ----------

def load_table(sql: str, params=()) -> pd.DataFrame:
    conn = database.get_conn()
    try:
        return pd.read_sql(sql, conn, params=params)
    except Exception:
        return pd.DataFrame()
    finally:
        conn.close()


@st.cache_data(ttl=86400)
def stock_name(code: str) -> str:
    from stock_agents.data import finmind
    return finmind.fetch_stock_name(code)


def load_price(code: str) -> pd.DataFrame:
    df = load_table("SELECT * FROM daily_price WHERE stock_id=? ORDER BY date", (code,))
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


def data_is_stale(price: pd.DataFrame) -> bool:
    if price.empty:
        return True
    return price["date"].max().date() < date.today() - timedelta(days=3)


def sync(code: str) -> None:
    from stock_agents.data import pipeline
    pipeline.sync_stock(code)


# ---------- 分析結果正規化（快速/完整共用一個渲染器） ----------

def to_10(score: int) -> int:
    """-100~100 → 0~10"""
    return round((score + 100) / 20)


def composite_label(v: int) -> str:
    if v >= 8:
        return "強勢"
    if v >= 6:
        return "可觀察"
    if v >= 4:
        return "中性"
    return "弱勢"


AGENT_ZH = {"technical": "技術面", "fundamental": "基本面", "chips": "籌碼面", "sentiment": "消息面"}
DIR_ZH = {"up": ("偏多", "price-up"), "down": ("偏空", "price-down"), "flat": ("盤整", "price-flat"),
          "bullish": ("偏多", "price-up"), "bearish": ("偏空", "price-down"), "sideways": ("盤整", "price-flat")}


def normalize_chain(chain: dict) -> dict:
    """完整 council 決策鏈 → 顯示用結構"""
    scores, confs = {}, []
    for key, rep in chain["reports"].items():
        if rep:
            scores[AGENT_ZH[key]] = (to_10(rep["score"]), rep["confidence"], rep["summary"])
            confs.append(((rep["score"] + 100) / 20, rep["confidence"]))
    composite = round(sum(s * c for s, c in confs) / sum(c for _, c in confs)) if confs else None
    p, d = chain["prediction"], chain["decision"]
    return {
        "kind": "完整 AI 決策",
        "created_at": chain.get("created_at", ""),
        "composite": composite,
        "scores": scores,
        "summary": d["reasoning"],
        "action": d["action"],
        "entry": d["entry_price"],
        "stop": d["stop_loss"],
        "tp": d["take_profit"],
        "conviction": d["conviction"],
        "direction": p["direction"],
        "dir_conf": round(p["confidence"] * 10),
        "expected_move": p["expected_move_pct"],
        "rationale": p["rationale"],
        "risk": chain.get("risk"),
    }


def normalize_technical(rep: dict, code: str) -> dict:
    """快速技術分析 → 顯示用結構"""
    return {
        "kind": "快速技術分析",
        "created_at": "",
        "composite": None,
        "scores": {"技術面": (to_10(rep["score"]), rep["confidence"], rep["summary"])},
        "summary": rep["summary"],
        "action": "buy" if (rep["trend"] == "bullish" and rep["entry_price"]) else "hold",
        "entry": rep["entry_price"],
        "stop": rep["stop_loss"],
        "tp": rep["take_profit"],
        "conviction": rep["confidence"],
        "direction": rep["trend"],
        "dir_conf": round(rep["confidence"] * 10),
        "expected_move": None,
        "rationale": "；".join(rep["reasons"]),
        "risk": None,
    }


def latest_chain_today(code: str) -> dict | None:
    df = load_table(
        "SELECT chain_json FROM decisions WHERE stock_id=? AND date(created_at)=date('now') "
        "ORDER BY id DESC LIMIT 1", (code,),
    )
    return json.loads(df.iloc[0]["chain_json"]) if not df.empty else None


# ---------- 渲染 ----------

def render_price_header(code: str, price: pd.DataFrame) -> None:
    last = price.iloc[-1]
    prev = float(price.iloc[-2]["close"]) if len(price) > 1 else float(last["close"])
    close = float(last["close"])
    chg, chg_pct = close - prev, (close / prev - 1) * 100 if prev else 0
    cls = "price-up" if chg > 0 else ("price-down" if chg < 0 else "price-flat")
    sign = "+" if chg > 0 else ""
    name = stock_name(code)
    st.markdown(f"### {code} {name}")
    st.markdown(
        f"<div class='big-price {cls}'>{close:,.2f} "
        f"<span style='font-size:1.3rem'>{sign}{chg:.2f} ({sign}{chg_pct:.2f}%)</span></div>",
        unsafe_allow_html=True,
    )
    st.caption(f"資料日期：{last['date'].date()}")
    c = st.columns(5)
    c[0].metric("開盤", f"{last['open']:,.2f}")
    c[1].metric("最高", f"{last['max']:,.2f}")
    c[2].metric("最低", f"{last['min']:,.2f}")
    c[3].metric("昨收", f"{prev:,.2f}")
    c[4].metric("成交量", f"{last['Trading_Volume'] / 1000:,.0f} 張")


def render_candles(price: pd.DataFrame, days: int = 60) -> None:
    df = price.tail(days).copy()
    df["ma5"] = price["close"].rolling(5).mean().tail(days)
    df["ma20"] = price["close"].rolling(20).mean().tail(days)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df["date"], open=df["open"], high=df["max"], low=df["min"], close=df["close"],
        increasing_line_color="#ff4b4b", increasing_fillcolor="#ff4b4b",
        decreasing_line_color="#2ecc71", decreasing_fillcolor="#2ecc71",
        name="日K",
    ))
    fig.add_trace(go.Scatter(x=df["date"], y=df["ma5"], line=dict(color="#f5a623", width=1), name="MA5"))
    fig.add_trace(go.Scatter(x=df["date"], y=df["ma20"], line=dict(color="#4a90d9", width=1), name="MA20"))
    fig.update_layout(
        height=380, margin=dict(l=10, r=10, t=10, b=10),
        xaxis_rangeslider_visible=False, template="plotly_dark",
        legend=dict(orientation="h", y=1.05),
        xaxis=dict(type="category", nticks=8),
    )
    st.plotly_chart(fig, config={"displayModeBar": False})


def render_analysis(r: dict) -> None:
    st.markdown(f"## AI 投資評分　`{r['kind']}`")

    cols = st.columns([1.2] + [1] * max(len(r["scores"]), 1))
    with cols[0]:
        if r["composite"] is not None:
            st.markdown(
                f"<div class='composite'><div class='value'>{r['composite']}</div>"
                f"<div class='label'>綜合評分 · {composite_label(r['composite'])}</div></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='score-card'><div class='label'>綜合評分</div>"
                "<div class='value'>—</div><div class='label'>跑完整決策才有</div></div>",
                unsafe_allow_html=True,
            )
    for col, (label, (v, conf, _)) in zip(cols[1:], r["scores"].items()):
        with col:
            st.markdown(
                f"<div class='score-card'><div class='label'>{label}</div>"
                f"<div class='value'>{v}/10</div><div class='label'>信心 {conf:.0%}</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown(f"<div class='summary-box'>{r['summary']}</div>", unsafe_allow_html=True)

    # ---- 買進建議 ----
    st.markdown("## 🎯 今日操作建議")
    if r["action"] == "buy" and r["entry"]:
        a, b, c = st.columns(3)
        with a:
            st.markdown(f"<div class='advice-box'>建議買進<br><span class='num'>{r['entry']}</span></div>",
                        unsafe_allow_html=True)
        with b:
            st.markdown(f"<div class='advice-box'>目標價<br><span class='num price-up'>{r['tp'] or '—'}</span></div>",
                        unsafe_allow_html=True)
        with c:
            st.markdown(f"<div class='advice-box'>停損價<br><span class='num price-down'>{r['stop'] or '—'}</span></div>",
                        unsafe_allow_html=True)
        if r["risk"]:
            rk = r["risk"]
            if rk["shares"]:
                st.caption(f"風控核准部位：{rk['shares']:,} 股（{rk['lots']} 張），市值約 {rk['position_value']:,.0f}")
            else:
                st.caption(f"風控裁定：{rk['verdict']}")
    elif r["action"] == "sell":
        st.warning("📉 系統建議：**賣出／不持有**。若手上有此股票建議減碼，空手則暫勿進場。")
    else:
        st.info("⏸️ 系統建議：**觀望**。目前訊號不足以進場，等待更明確的方向。")

    # ---- 短期方向預測 ----
    st.markdown("## 🔮 短期方向預測")
    zh, cls = DIR_ZH.get(r["direction"], ("未知", "price-flat"))
    move = f"　預期 {r['expected_move']:+.1f}%" if r["expected_move"] is not None else ""
    st.markdown(
        f"<div class='direction-box'><span class='{cls}' style='font-size:1.6rem;font-weight:700'>"
        f"{'📈' if zh == '偏多' else ('📉' if zh == '偏空' else '➡️')} {zh}</span>"
        f"　<span style='color:#9aa0a6'>信心 {r['dir_conf']}/10{move}</span></div>",
        unsafe_allow_html=True,
    )
    st.progress(min(max(r["dir_conf"] / 10, 0.0), 1.0))
    st.caption(r["rationale"] + "　※以上為 AI 推估，僅供參考，不構成投資建議")


# ---------- 主頁面 ----------

st.title("📊 StockCouncil")
tab_analyze, tab_paper, tab_decisions, tab_reports = st.tabs(
    ["🔍 個股分析", "💰 模擬帳戶", "🧠 決策鏈", "📝 Agent 報告"]
)

with tab_analyze:
    from stock_agents.config import CONFIG

    watchlist = [str(s) for s in CONFIG["watchlist"]]
    c1, c2 = st.columns([1, 2])
    with c1:
        code = st.text_input("輸入台股代號", value=st.session_state.get("sa_code", "2330"),
                             placeholder="例如 2330、0050、00939").strip()
    with c2:
        pick = st.radio("或快速選擇", ["(自行輸入)"] + watchlist, horizontal=True, label_visibility="visible")
        if pick != "(自行輸入)":
            code = pick
    st.session_state["sa_code"] = code

    b1, b2, b3, _ = st.columns([1, 1.2, 1.6, 2])
    do_fetch = b1.button("🔄 更新資料")
    do_quick = b2.button("⚡ 快速技術分析")
    do_full = b3.button("🧠 完整 AI 決策（約 3-4 分鐘）")

    if code:
        price = load_price(code)

        if do_fetch or ((do_quick or do_full) and data_is_stale(price)):
            with st.spinner(f"從 FinMind 抓取 {code} 資料中..."):
                try:
                    sync(code)
                    price = load_price(code)
                except Exception as e:
                    st.error(f"資料抓取失敗：{e}")

        if price.empty:
            st.info("尚無此股票的資料，點「🔄 更新資料」抓取（約 10 秒）。代號需為台股上市櫃代碼。")
        else:
            render_price_header(code, price)
            st.markdown("#### 日 K 線圖（近 60 個交易日）")
            render_candles(price)

            result_key = f"sa_result_{code}"

            if do_quick:
                from stock_agents.agents import technical
                from stock_agents.data import pipeline
                with st.status("技術面分析師分析中...", expanded=False):
                    pkg = pipeline.build_analysis_package(code)
                    rep = technical.analyze(pkg)
                st.session_state[result_key] = normalize_technical(rep.model_dump(), code)

            if do_full:
                from stock_agents.graph import council
                with st.status("多 Agent 決策流程執行中（四分析師 → 預測 → 辯論 → 經理 → 風控）...",
                               expanded=True) as status:
                    chain = council.run_council(code, progress=st.write)
                    status.update(label="決策完成", state="complete", expanded=False)
                st.session_state[result_key] = normalize_chain(chain)

            # 顯示：本次結果 > 今日既有決策
            shown = st.session_state.get(result_key)
            if shown is None:
                cached = latest_chain_today(code)
                if cached:
                    shown = normalize_chain(cached)
                    st.caption("（顯示今日已產生的決策，點上方按鈕可重新分析）")
            if shown:
                render_analysis(shown)
            else:
                st.info("點「⚡ 快速技術分析」（約 30 秒，1 次 LLM 呼叫）或「🧠 完整 AI 決策」（四分析師+辯論+風控）開始分析。")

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
        st.info("尚無決策紀錄，先在「個股分析」跑一次完整 AI 決策")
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
                    st.metric(AGENT_ZH.get(name, name), f"{rep['score']:+d}", f"conf {rep['confidence']:.2f}")
                    st.caption(rep["summary"])
                else:
                    st.metric(AGENT_ZH.get(name, name), "N/A")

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
