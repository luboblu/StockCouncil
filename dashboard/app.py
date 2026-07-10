"""StockCouncil Streamlit 儀表板（簡約版）

啟動：streamlit run dashboard/app.py
側欄選股與分析深度，主畫面：報價 / K線 / AI 評分 / 操作建議 / 方向預測 / 推理過程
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
#MainMenu, footer, header { visibility: hidden; }
.block-container { max-width: 1000px; padding-top: 2rem; }

.big-price { font-size: 2.8rem; font-weight: 700; line-height: 1.1; letter-spacing: -0.02em; }
.price-up   { color: #ff5252; }
.price-down { color: #26c281; }
.price-flat { color: #9aa0a6; }

.card { background: transparent; border: 1px solid #2a2f3a; border-radius: 12px;
        padding: 14px 12px; text-align: center; }
.card .label { color: #8b929c; font-size: 0.82rem; margin-bottom: 2px; }
.card .value { font-size: 1.6rem; font-weight: 700; }

.composite { border: 1px solid #f5a623; border-radius: 12px; padding: 14px 12px; text-align: center; }
.composite .value { font-size: 2.4rem; font-weight: 800; color: #f5a623; line-height: 1; }
.composite .label { color: #8b929c; font-size: 0.82rem; margin-top: 4px; }

.summary { border-left: 3px solid #f5a623; padding: 4px 0 4px 14px;
           color: #cfd3d9; line-height: 1.8; margin: 12px 0; }

.advice .num { font-size: 1.9rem; font-weight: 700; }

.direction { border: 1px solid #2a2f3a; border-radius: 12px; padding: 16px 18px; }

h2, h3 { letter-spacing: 0.01em; }
</style>
""", unsafe_allow_html=True)


# ---------- 資料 ----------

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


def ensure_data(code: str) -> pd.DataFrame:
    """有資料且未過期直接回傳；否則自動抓取"""
    price = load_price(code)
    stale = price.empty or price["date"].max().date() < date.today() - timedelta(days=3)
    if stale:
        from stock_agents.data import pipeline
        with st.spinner(f"更新 {code} 資料中..."):
            pipeline.sync_stock(code)
        price = load_price(code)
    return price


# ---------- 正規化 ----------

AGENT_ZH = {"technical": "技術面", "fundamental": "基本面", "chips": "籌碼面", "sentiment": "消息面"}
DIR_ZH = {"up": ("偏多", "price-up"), "down": ("偏空", "price-down"), "flat": ("盤整", "price-flat"),
          "bullish": ("偏多", "price-up"), "bearish": ("偏空", "price-down"), "sideways": ("盤整", "price-flat")}


def to_10(score: int) -> int:
    return round((score + 100) / 20)


def composite_label(v: int) -> str:
    return "強勢" if v >= 8 else "可觀察" if v >= 6 else "中性" if v >= 4 else "弱勢"


def normalize_chain(chain: dict) -> dict:
    scores, weighted = {}, []
    for key, rep in chain["reports"].items():
        if rep:
            scores[AGENT_ZH[key]] = (to_10(rep["score"]), rep["confidence"])
            weighted.append(((rep["score"] + 100) / 20, rep["confidence"]))
    p, d = chain["prediction"], chain["decision"]
    return {
        "kind": "完整決策",
        "composite": round(sum(s * c for s, c in weighted) / sum(c for _, c in weighted)) if weighted else None,
        "scores": scores,
        "summary": d["reasoning"],
        "action": d["action"],
        "entry": d["entry_price"], "stop": d["stop_loss"], "tp": d["take_profit"],
        "direction": p["direction"], "dir_conf": round(p["confidence"] * 10),
        "expected_move": p["expected_move_pct"], "rationale": p["rationale"],
        "risk": chain.get("risk"), "chain": chain,
    }


def normalize_technical(rep: dict) -> dict:
    return {
        "kind": "快速分析",
        "composite": None,
        "scores": {"技術面": (to_10(rep["score"]), rep["confidence"])},
        "summary": rep["summary"],
        "action": "buy" if (rep["trend"] == "bullish" and rep["entry_price"]) else "hold",
        "entry": rep["entry_price"], "stop": rep["stop_loss"], "tp": rep["take_profit"],
        "direction": rep["trend"], "dir_conf": round(rep["confidence"] * 10),
        "expected_move": None, "rationale": "；".join(rep["reasons"]),
        "risk": None, "chain": None,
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
    chg = close - prev
    chg_pct = (close / prev - 1) * 100 if prev else 0
    cls = "price-up" if chg > 0 else "price-down" if chg < 0 else "price-flat"
    sign = "+" if chg > 0 else ""
    st.markdown(f"### {code} {stock_name(code)}")
    st.markdown(
        f"<div class='big-price {cls}'>{close:,.2f}"
        f" <span style='font-size:1.15rem'>{sign}{chg:.2f}（{sign}{chg_pct:.2f}%）</span></div>",
        unsafe_allow_html=True,
    )
    c = st.columns(5)
    for col, (label, v) in zip(c, [
        ("開盤", f"{last['open']:,.2f}"), ("最高", f"{last['max']:,.2f}"),
        ("最低", f"{last['min']:,.2f}"), ("昨收", f"{prev:,.2f}"),
        ("成交量", f"{last['Trading_Volume'] / 1000:,.0f} 張"),
    ]):
        col.markdown(f"<div class='card'><div class='label'>{label}</div>"
                     f"<div class='value' style='font-size:1.15rem'>{v}</div></div>",
                     unsafe_allow_html=True)
    st.caption(f"資料日期 {last['date'].date()}（分析時自動更新）")


def render_candles(price: pd.DataFrame, days: int = 60) -> None:
    df = price.tail(days).copy()
    df["ma5"] = price["close"].rolling(5).mean().tail(days)
    df["ma20"] = price["close"].rolling(20).mean().tail(days)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df["date"], open=df["open"], high=df["max"], low=df["min"], close=df["close"],
        increasing_line_color="#ff5252", increasing_fillcolor="#ff5252",
        decreasing_line_color="#26c281", decreasing_fillcolor="#26c281", name="日K",
    ))
    fig.add_trace(go.Scatter(x=df["date"], y=df["ma5"], line=dict(color="#f5a623", width=1), name="MA5"))
    fig.add_trace(go.Scatter(x=df["date"], y=df["ma20"], line=dict(color="#4a90d9", width=1), name="MA20"))
    fig.update_layout(
        height=340, margin=dict(l=0, r=0, t=0, b=0),
        xaxis_rangeslider_visible=False, template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.08),
        xaxis=dict(type="category", nticks=8),
    )
    st.plotly_chart(fig, config={"displayModeBar": False})


def render_reasoning(chain: dict) -> None:
    """完整決策的推理過程（分析師 → 預測 → 辯論 → 經理 → 風控）"""
    st.markdown("###### 四位分析師")
    cols = st.columns(4)
    for col, (name, rep) in zip(cols, chain["reports"].items()):
        with col:
            if rep:
                st.metric(AGENT_ZH.get(name, name), f"{rep['score']:+d}", f"信心 {rep['confidence']:.2f}")
                st.caption(rep["summary"])
            else:
                st.metric(AGENT_ZH.get(name, name), "N/A")

    st.markdown("###### 多空辯論")
    for t in chain["debate"]:
        side = "多方" if t["side"] == "bull" else "空方"
        with st.expander(f"第 {t['round']} 輪・{side}"):
            for p in t["points"]:
                st.write(f"- {p}")
            st.info(f"反駁：{t['rebuttal']}")

    st.markdown("###### 經理裁決")
    d = chain["decision"]
    st.caption(d["reasoning"])
    r = chain["risk"]
    st.markdown("###### 風控")
    st.write(f"裁定 **{r['verdict'].upper()}**"
             + (f"，核准 {r['shares']:,} 股（市值 {r['position_value']:,.0f}）" if r["shares"] else ""))
    for reason in r["reasons"]:
        st.write(f"- {reason}")


def render_analysis(r: dict) -> None:
    st.markdown(f"## AI 投資評分 <span style='color:#8b929c;font-size:0.9rem'>{r['kind']}</span>",
                unsafe_allow_html=True)

    n = len(r["scores"])
    cols = st.columns([1.3] + [1] * max(n, 1)) if r["composite"] is not None else st.columns(max(n, 1))
    ci = 0
    if r["composite"] is not None:
        with cols[0]:
            st.markdown(
                f"<div class='composite'><div class='value'>{r['composite']}</div>"
                f"<div class='label'>綜合評分・{composite_label(r['composite'])}</div></div>",
                unsafe_allow_html=True)
        ci = 1
    for col, (label, (v, conf)) in zip(cols[ci:], r["scores"].items()):
        with col:
            st.markdown(
                f"<div class='card'><div class='label'>{label}</div><div class='value'>{v}<span "
                f"style='font-size:0.9rem;color:#8b929c'>/10</span></div>"
                f"<div class='label'>信心 {conf:.0%}</div></div>",
                unsafe_allow_html=True)

    st.markdown(f"<div class='summary'>{r['summary']}</div>", unsafe_allow_html=True)

    st.markdown("## 操作建議")
    if r["action"] == "buy" and r["entry"]:
        cols = st.columns(3)
        for col, (label, v, cls) in zip(cols, [
            ("建議買進", r["entry"], ""), ("目標價", r["tp"] or "—", "price-up"),
            ("停損價", r["stop"] or "—", "price-down"),
        ]):
            col.markdown(f"<div class='card advice'><div class='label'>{label}</div>"
                         f"<div class='num {cls}'>{v}</div></div>", unsafe_allow_html=True)
        if r["risk"] and r["risk"]["shares"]:
            st.caption(f"風控核准部位：{r['risk']['shares']:,} 股（{r['risk']['lots']} 張），"
                       f"市值約 {r['risk']['position_value']:,.0f}")
    elif r["action"] == "sell":
        st.warning("建議 **賣出／不持有** — 持有者宜減碼，空手者暫勿進場")
    else:
        st.info("建議 **觀望** — 訊號不足，等待更明確的方向")

    st.markdown("## 短期方向預測")
    zh, cls = DIR_ZH.get(r["direction"], ("未知", "price-flat"))
    move = f"　預期 {r['expected_move']:+.1f}%" if r["expected_move"] is not None else ""
    st.markdown(
        f"<div class='direction'><span class='{cls}' style='font-size:1.5rem;font-weight:700'>{zh}</span>"
        f"<span style='color:#8b929c'>　信心 {r['dir_conf']}/10{move}</span></div>",
        unsafe_allow_html=True)
    st.progress(min(max(r["dir_conf"] / 10, 0.0), 1.0))
    st.caption(r["rationale"])
    st.caption("※ AI 推估僅供參考，不構成投資建議")

    if r["chain"]:
        with st.expander("查看完整推理過程（分析師・辯論・經理・風控）"):
            render_reasoning(r["chain"])


# ---------- 側欄 ----------

from stock_agents.config import CONFIG  # noqa: E402

WATCHLIST = [str(s) for s in CONFIG["watchlist"]]

with st.sidebar:
    st.markdown("## 📊 StockCouncil")
    page = st.radio("頁面", ["個股分析", "模擬帳戶"], label_visibility="collapsed")
    st.divider()

    if page == "個股分析":
        def _apply_pill():
            if st.session_state.get("pill"):
                st.session_state.code_input = st.session_state.pill
                st.session_state.pill = None

        code = st.text_input("台股代號", key="code_input",
                             value=st.session_state.get("code_input", "2330"),
                             placeholder="2330 / 0050 / 00939").strip()
        st.pills("常用", WATCHLIST, key="pill", on_change=_apply_pill)
        depth = st.radio("分析深度", ["快速（約 30 秒）", "完整（約 3-4 分鐘）"],
                         help="快速＝技術面分析師 1 次呼叫；完整＝四分析師＋多空辯論＋經理＋風控")
        go_btn = st.button("開始分析", type="primary", use_container_width=True)
        st.caption("資料過期時會自動更新")


# ---------- 個股分析 ----------

if page == "個股分析":
    if not code:
        st.info("在左側輸入台股代號開始")
        st.stop()

    price = ensure_data(code) if go_btn else load_price(code)
    if price.empty and not go_btn:
        price = ensure_data(code)
    if price.empty:
        st.error("查無此代號的資料，請確認是台股上市櫃代碼")
        st.stop()

    render_price_header(code, price)
    render_candles(price)

    result_key = f"result_{code}"

    if go_btn:
        if depth.startswith("快速"):
            from stock_agents.agents import technical
            from stock_agents.data import pipeline
            with st.spinner("技術面分析師分析中..."):
                rep = technical.analyze(pipeline.build_analysis_package(code))
            st.session_state[result_key] = normalize_technical(rep.model_dump())
        else:
            from stock_agents.graph import council
            with st.status("多 Agent 決策流程執行中...", expanded=True) as s:
                chain = council.run_council(code, progress=st.write)
                s.update(label="決策完成", state="complete", expanded=False)
            st.session_state[result_key] = normalize_chain(chain)

    shown = st.session_state.get(result_key)
    if shown is None:
        cached = latest_chain_today(code)
        if cached:
            shown = normalize_chain(cached)
            st.caption("顯示今日已產生的決策（左側可重新分析）")
    if shown:
        render_analysis(shown)
    else:
        st.info("左側選擇分析深度後，點「開始分析」")

# ---------- 模擬帳戶 ----------

else:
    from stock_agents.execution import paper_trading

    s = paper_trading.status()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("初始資金", f"{s['initial_capital']:,.0f}")
    c2.metric("目前權益", f"{s['equity']:,.0f}", f"{s['return_pct']:+.2f}%")
    c3.metric("現金", f"{s['cash']:,.0f}")
    c4.metric("持倉檔數", len(s["positions"]))

    curve = s["equity_curve"]
    if not curve.empty:
        st.markdown("#### 權益曲線")
        st.line_chart(curve.set_index("date")["equity"])

    if s["positions"]:
        st.markdown("#### 持倉")
        for p in s["positions"]:
            st.text(p)

    trades = s["trades"]
    if not trades.empty:
        st.markdown("#### 交易紀錄")
        st.dataframe(trades, width="stretch")

    st.markdown("#### 歷史決策")
    decisions = load_table("SELECT * FROM decisions ORDER BY created_at DESC LIMIT 50")
    if decisions.empty:
        st.caption("尚無決策紀錄")
    else:
        st.dataframe(decisions[["created_at", "stock_id", "action", "verdict"]], width="stretch")
        options = [
            f"#{row['id']}　{row['created_at'][:16]}　{row['stock_id']} → {row['action']}/{row['verdict']}"
            for _, row in decisions.iterrows()
        ]
        pick = st.selectbox("查看推理過程", options)
        chain = json.loads(decisions.iloc[options.index(pick)]["chain_json"])
        render_reasoning(chain)
