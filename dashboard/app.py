"""StockCouncil Streamlit 儀表板（明亮簡約版）

啟動：streamlit run dashboard/app.py
單頁應用：側欄選股與分析深度，主畫面顯示報價 / K線 / AI 評分 / 操作建議 / 方向預測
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
.block-container { max-width: 980px; padding-top: 2rem; }

.big-price { font-size: 2.8rem; font-weight: 700; line-height: 1.1; letter-spacing: -0.02em; }
.price-up   { color: #e0364d; }
.price-down { color: #0e9f6e; }
.price-flat { color: #6b7280; }

.card { background: #ffffff; border: 1px solid #e5e7eb; border-radius: 12px;
        padding: 14px 12px; text-align: center;
        box-shadow: 0 1px 2px rgba(16,24,40,.04); }
.card .label { color: #6b7280; font-size: 0.82rem; margin-bottom: 2px; }
.card .value { font-size: 1.6rem; font-weight: 700; color: #1f2328; }

.composite { background: #fffbeb; border: 1px solid #f5a623; border-radius: 12px;
             padding: 14px 12px; text-align: center; }
.composite .value { font-size: 2.4rem; font-weight: 800; color: #d97706; line-height: 1; }
.composite .label { color: #92700c; font-size: 0.82rem; margin-top: 4px; }

.summary { border-left: 3px solid #f5a623; padding: 4px 0 4px 14px;
           color: #374151; line-height: 1.8; margin: 12px 0; }

.advice .num { font-size: 1.9rem; font-weight: 700; }

.direction { background: #ffffff; border: 1px solid #e5e7eb; border-radius: 12px;
             padding: 16px 18px; box-shadow: 0 1px 2px rgba(16,24,40,.04); }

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
        increasing_line_color="#e0364d", increasing_fillcolor="#e0364d",
        decreasing_line_color="#0e9f6e", decreasing_fillcolor="#0e9f6e", name="日K",
    ))
    fig.add_trace(go.Scatter(x=df["date"], y=df["ma5"], line=dict(color="#f59e0b", width=1.2), name="MA5"))
    fig.add_trace(go.Scatter(x=df["date"], y=df["ma20"], line=dict(color="#3b82f6", width=1.2), name="MA20"))
    fig.update_layout(
        height=340, margin=dict(l=0, r=0, t=0, b=0),
        xaxis_rangeslider_visible=False, template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.08),
        xaxis=dict(type="category", nticks=8),
    )
    st.plotly_chart(fig, config={"displayModeBar": False})


def render_reasoning(chain: dict) -> None:
    """完整決策的推理過程（分析師 → 辯論 → 經理 → 風控）"""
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
    st.markdown(f"## AI 投資評分 <span style='color:#6b7280;font-size:0.9rem'>{r['kind']}</span>",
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
                f"style='font-size:0.9rem;color:#6b7280'>/10</span></div>"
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
        f"<span style='color:#6b7280'>　信心 {r['dir_conf']}/10{move}</span></div>",
        unsafe_allow_html=True)
    st.progress(min(max(r["dir_conf"] / 10, 0.0), 1.0))
    st.caption(r["rationale"])
    st.caption("※ AI 推估僅供參考，不構成投資建議")

    if r["chain"]:
        with st.expander("查看完整推理過程（分析師・辯論・經理・風控）"):
            render_reasoning(r["chain"])


def render_history(code: str) -> None:
    """此股票的歷史決策（摺疊區）"""
    decisions = load_table(
        "SELECT * FROM decisions WHERE stock_id=? ORDER BY created_at DESC LIMIT 20", (code,),
    )
    if decisions.empty:
        return
    with st.expander(f"歷史決策（{len(decisions)} 筆）"):
        st.dataframe(decisions[["created_at", "action", "verdict"]], width="stretch")
        options = [
            f"{row['created_at'][:16]}　{row['action']}/{row['verdict']}"
            for _, row in decisions.iterrows()
        ]
        pick = st.selectbox("查看推理過程", options, key=f"hist_{code}")
        chain = json.loads(decisions.iloc[options.index(pick)]["chain_json"])
        render_reasoning(chain)


# ---------- 側欄 ----------

from stock_agents.config import CONFIG  # noqa: E402

WATCHLIST = [str(s) for s in CONFIG["watchlist"]]

with st.sidebar:
    st.markdown("## 📊 StockCouncil")
    st.caption("多 Agent 台股分析")
    page = st.radio("頁面", ["每日訊號報告", "個股分析", "設定"], horizontal=True)
    st.divider()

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


# ---------- 每日訊號報告 ----------

def render_daily_report() -> None:
    """和 CLI、Telegram 用同一份 DailyReport；提醒一律來自 rep.warnings"""
    from stock_agents.portfolio import load_holdings, snapshot_complete, update_stops
    from stock_agents.report.daily import (DISCLAIMER, GLOSSARY, build_daily_report, card_lines, collect_signals,
                                           holding_lines, unchecked_lines)
    from stock_agents.universe import members

    st.markdown("### 📈 每日訊號報告")
    from stock_agents.universe import report_uses_llm

    use_llm = st.checkbox("用 AI 寫白話理由（一天一次；失敗會自動改用程式模板）", value=report_uses_llm())
    if not st.button("產生今日報告", type="primary"):
        st.info("按「產生今日報告」。資料請先用 python main.py fetch --all 更新")
        return
    from stock_agents import trading_calendar

    for m in trading_calendar.prepare():   # 和 CLI 一樣，12 月先準備明年日曆
        st.caption(m)
    holdings, holdings_note = load_holdings()
    held = [h.stock_id for h in holdings]
    universe_ids = [m.stock_id for m in members()]
    ids = list(dict.fromkeys(universe_ids + held))
    with st.spinner("計算訊號與回測中..."):
        signals, regime, missing = collect_signals(ids)
        stops = (update_stops(holdings, {s.stock_id: s for s in signals})
                 if holdings or snapshot_complete(holdings_note) else {})
        if not signals:
            st.error("沒有任何股票有資料，請先執行 python main.py fetch --all")
            return
        try:
            from stock_agents.backtest.signal_backtest import backtest_from_db

            backtest, _ = backtest_from_db(universe_ids, None)
        except Exception as e:
            st.caption(f"回測沒有成功：{e}")
            backtest = None
        rep = build_daily_report(signals, regime=regime, backtest=backtest, use_llm=use_llm,
                                 holdings=holdings, stops=stops, holdings_note=holdings_note,
                                 missing_reasons=getattr(missing, "reasons", None))

    st.caption(f"{rep.as_of} 盤後，供 {rep.valid_for or '下一個交易日（日期未確認）'} 參考｜{rep.market_line}")
    if rep.backtest_headline:
        st.markdown(f"**回測**：{rep.backtest_headline}")
    for w in rep.warnings:
        st.warning(w)
    if missing:
        st.caption("沒有資料：" + "、".join(missing))
    if rep.holdings_note:
        st.caption(rep.holdings_note)
    if rep.holdings or rep.unchecked:
        st.markdown("#### 你手上的股票")
        for c in rep.holdings:
            st.text("\n".join(holding_lines(c)))
        for u in rep.unchecked:
            st.text("\n".join(unchecked_lines(u)))
    st.markdown("#### 有參考買點")
    if not rep.featured:
        st.write("今天沒有")
    for c in rep.featured:
        st.text("\n".join(card_lines(c)))
    if rep.others:
        st.markdown("#### 觀望")
        for c in rep.others:
            st.write(f"{c.signal.stock_id} {c.name}：{c.signal.stance_label}，{c.reason}")
    with st.expander("📖 名詞"):
        for g in GLOSSARY:
            st.write("・" + g)
    st.caption(DISCLAIMER)


def render_settings() -> None:
    """選股範圍設定：和 python main.py universe 存同一個個人設定檔"""
    from stock_agents import universe

    st.markdown("### ⚙️ 選股範圍設定")
    cfg = universe.universe_config()
    groups = universe.known_groups()
    picked = st.multiselect("要看哪幾組", groups, default=[g for g in cfg["groups"] if g in groups],
                            format_func=lambda g: f"{universe.GROUP_LABELS.get(g, g)}（{len(cfg.get(g) or [])} 檔）")
    custom = st.text_input("自選代號（逗號分隔）", value=", ".join(cfg.get("custom") or []),
                           placeholder="例如 2603, 00878")
    max_daily = st.slider("每天最多列出幾檔有買點的股票", *universe.MAX_DAILY_RANGE, int(cfg["max_daily"]))
    use_llm = st.checkbox("每日報告用 AI 寫白話理由（一天一次，用你的 Claude 訂閱）", value=universe.report_uses_llm())
    if st.button("儲存", type="primary"):
        try:
            universe.save_settings({
                "groups": picked,
                "custom": [c for c in custom.replace("，", ",").split(",") if c.strip()],
                "max_daily": max_daily,
                "use_llm": use_llm,
            })
            st.success("已儲存，下次產生報告就會用新的設定")
        except ValueError as e:
            st.error(str(e))
    st.text(universe.describe())
    st.caption("新手建議先用大型權值股和大盤型 ETF：成交量大，比較不會被少數人炒作。")


if page == "每日訊號報告":
    render_daily_report()
    st.stop()
if page == "設定":
    render_settings()
    st.stop()


# ---------- 主畫面 ----------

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

render_history(code)
