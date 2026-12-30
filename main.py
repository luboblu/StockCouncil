"""多 Agent 台股投資決策系統 — CLI 入口

用法:
  python main.py fetch 2330          抓取一檔股票的完整資料到 SQLite
  python main.py fetch --all         抓取 config.yaml watchlist 全部股票
  python main.py package 2330        顯示分析資料包（Phase 1 驗收）
  python main.py signal 2330         每日訊號：偏多/中性/偏空與參考價位（純程式，免 LLM）
  python main.py signal --all        watchlist 全部股票的訊號
  python main.py backtest-signals    訊號回測：樣本內外分開，和 0050 含息比較（純程式，免 LLM）
  python main.py universe            顯示或修改選股範圍（--groups / --add / --remove / --max-daily / --llm）
  python main.py portfolio           檢查持股匯出檔（portfolio/ 資料夾）讀得對不對
  python main.py report [--send]     每日訊號報告：訊號 + 回測提醒 + 白話理由（AI 一天一次，失敗退回模板）
  python main.py analyze 2330        技術面分析師 Agent 分析（需 Claude Code 登入或 API key）
  python main.py analyze --all       分析 watchlist 全部股票（Phase 2 驗收）
  python main.py council 2330        完整多 Agent 決策流程（Phase 3 驗收）
  python main.py backtest 2330 --strategy rule        均線基準策略回測（免 API 費）
  python main.py backtest 2330 --strategy llm --months 6   LLM 技術面策略回測（每週決策一次）
  python main.py paper run [2330|--all]  模擬交易：更新資料→council→虛擬下單→推播
  python main.py paper status            模擬帳戶現況與損益
"""
from __future__ import annotations

import argparse
import json
import sys

# Windows 主控台中文輸出
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from stock_agents.config import CONFIG
from stock_agents.data import pipeline


def cmd_fetch(stock_ids: list[str]) -> None:
    for sid in stock_ids:
        print(f"[fetch] {sid} 抓取中...")
        counts = pipeline.sync_stock(sid)
        for table, n in counts.items():
            print(f"  {table}: {n} 筆")
    print("[fetch] 加權指數（大盤濾網用）抓取中...")
    try:
        print(f"  market_index: {pipeline.sync_market()} 筆")
    except Exception as e:  # 大盤抓不到不影響個股資料
        print(f"  ! 加權指數抓取失敗，略過：{e}")
    print("完成。")


def cmd_package(stock_id: str) -> None:
    pkg = pipeline.build_analysis_package(stock_id)
    print(json.dumps(pkg["snapshot"], ensure_ascii=False, indent=2))
    print(f"\n近 30 日指標: {len(pkg['recent_indicators'])} 筆")
    print(f"三大法人近 10 日買賣超: {json.dumps(pkg['chips_10d_net'], ensure_ascii=False)}")
    print(f"近 6 月營收: {json.dumps(pkg['revenue_6m'], ensure_ascii=False)}")


def cmd_analyze(stock_ids: list[str]) -> None:
    _require_credentials()
    from stock_agents.agents import technical  # 延遲 import，fetch 不需要 API key

    for sid in stock_ids:
        print(f"\n{'=' * 50}")
        print(f"[技術面分析師] {sid}")
        print("=" * 50)
        pkg = pipeline.build_analysis_package(sid)
        report = technical.analyze(pkg)
        trend_zh = {"bullish": "看多", "bearish": "看空", "sideways": "盤整"}[report.trend]
        print(f"趨勢: {trend_zh}  評分: {report.score:+d}  信心度: {report.confidence:.2f}")
        print(f"結論: {report.summary}")
        print(f"進場: {report.entry_price}  停損: {report.stop_loss}  停利: {report.take_profit}  框架: {report.timeframe}")
        print("理由:")
        for r in report.reasons:
            print(f"  - {r}")


def _require_credentials() -> None:
    """確認 LLM 後端可用：claude_cli 需要找得到 claude 執行檔；api 需要金鑰"""
    import os
    import shutil

    from stock_agents.llm import llm_config

    cfg = llm_config()
    if cfg["backend"] == "claude_cli":
        if not shutil.which(cfg["cli_path"]):
            print(f"找不到 Claude Code CLI（{cfg['cli_path']}）。請先安裝 Claude Code 並執行一次 `claude` 登入，"
                  "或把 config.yaml 的 llm.backend 改成 api。")
            sys.exit(1)
        return
    if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
        print("llm.backend 為 api，但找不到 Anthropic 憑證。請複製 .env.example 為 .env 並填入 ANTHROPIC_API_KEY。")
        sys.exit(1)


def cmd_council(stock_ids: list[str]) -> None:
    _require_credentials()
    from stock_agents.graph import council

    for sid in stock_ids:
        print(f"\n{'#' * 56}")
        print(f"# 多 Agent 決策流程：{sid}")
        print("#" * 56)
        chain = council.run_council(sid)

        d = chain["decision"]
        r = chain["risk"]
        print(f"\n{'=' * 56}")
        print(f"最終決策：{d['action'].upper()}  (conviction {d['conviction']:.2f})")
        if d["entry_price"]:
            print(f"進場 {d['entry_price']}  停損 {d['stop_loss']}  停利 {d['take_profit']}")
        print(f"經理理由：{d['reasoning']}")
        print(f"\n風控裁定：{r['verdict'].upper()}")
        if r["shares"]:
            print(f"核准部位：{r['shares']:,} 股（{r['lots']} 張），市值約 {r['position_value']:,.0f}，承擔風險 {r['risk_amount']:,.0f}")
        for reason in r["reasons"]:
            print(f"  - {reason}")
        print("=" * 56)


def cmd_backtest(stock_id: str, strategy_name: str, months: int, freq: int | None) -> None:
    import datetime as dt

    import pandas as pd

    from stock_agents.backtest import engine, metrics, strategies
    from stock_agents.data import finmind, indicators
    from stock_agents.db import database

    # 還原股價需 FinMind 贊助會員；免費層用原始價（現金股利除息日會有小幅失真）
    price = database.load_dataframe("daily_price", stock_id)
    if price.empty:
        print(f"{stock_id} 沒有日K資料，請先執行 fetch {stock_id}")
        sys.exit(1)

    ind = indicators.compute_indicators(price)
    if months:
        cutoff = pd.Timestamp(dt.date.today() - dt.timedelta(days=int(months * 30.5) + 90))
        ind = ind[ind["date"] >= cutoff].reset_index(drop=True)  # 多留 90 天當指標暖身

    if strategy_name == "rule":
        strat = strategies.RuleStrategy()
        freq = freq or 1   # 均線交叉要逐日偵測，且決策免費
    else:
        freq = freq or 5   # LLM 抽樣：週頻控制成本
        _require_credentials()
        chips_df = database.load_dataframe("institutional_investors", stock_id)
        revenue_df = database.load_dataframe("month_revenue", stock_id)
        strat = strategies.LLMTechnicalStrategy(stock_id, chips_df, revenue_df)
        n_points = max(0, (len(ind) - 60)) // freq + 1
        print(f"[backtest] LLM 策略：預估 {n_points} 次分析師呼叫（每 {freq} 個交易日一次）")

    print(f"[backtest] {stock_id} 重放中（{strat.name}）...")
    result = engine.run_backtest(
        stock_id, ind, strat.decide, strat.name, freq=freq, progress=print
    )

    print("[backtest] 抓取加權報酬指數（TAIEX 含息）作為大盤基準...")
    try:
        benchmark = finmind.fetch_benchmark(result.start, result.end)
    except Exception as e:
        print(f"  基準抓取失敗，略過比較：{e}")
        benchmark = None

    result.metrics = metrics.compute_metrics(result, benchmark)
    print()
    print(metrics.format_report(result))


def cmd_backtest_signals(stock_ids: list[str], months: int | None, subset: bool = False) -> None:
    """訊號回測（純程式，免 LLM）：樣本內外分開，和 0050 含息比較"""
    from stock_agents.backtest.signal_backtest import backtest_from_db, format_signal_backtest

    rep, messages = backtest_from_db(stock_ids, months, subset=subset)
    for m in messages:
        print(m)
    if rep is None:
        sys.exit(1)
    print(format_signal_backtest(rep))


def cmd_report(stock_ids: list[str], use_llm: bool, with_backtest: bool, send: bool) -> None:
    """每日訊號報告：訊號 + 回測提醒 + 白話理由（一天一次 LLM，失敗退回模板）"""
    from stock_agents.report.daily import build_daily_report, collect_signals, format_report_text, format_telegram

    from stock_agents.portfolio import load_holdings, snapshot_complete, update_stops

    from stock_agents import trading_calendar

    for m in trading_calendar.prepare():
        print(m)
    holdings, holdings_note = load_holdings()
    stock_ids = list(dict.fromkeys(list(stock_ids) + [h.stock_id for h in holdings]))
    signals, regime, missing = collect_signals(stock_ids)
    stops = (update_stops(holdings, {s.stock_id: s for s in signals})
             if holdings or snapshot_complete(holdings_note) else {})
    for sid in missing:
        print(f"{sid}：資料庫沒有資料，請先執行 python main.py fetch {sid}")
    if not signals:
        print("沒有任何股票有資料，請先執行 python main.py fetch --all")
        sys.exit(1)
    backtest = None
    if with_backtest:
        from stock_agents.backtest.signal_backtest import backtest_from_db

        try:
            held = {h.stock_id for h in holdings}
            backtest, _ = backtest_from_db([s for s in stock_ids if s not in held] or stock_ids, None)
        except Exception as e:  # 資料太少等狀況：報告照出，提醒「沒有回測」
            print(f"（回測沒有成功：{e}）")
    rep = build_daily_report(signals, regime=regime, backtest=backtest, use_llm=use_llm,
                             holdings=holdings, stops=stops, holdings_note=holdings_note,
                             missing_reasons=getattr(missing, "reasons", None))
    # 排程寫進日誌時（不是終端機）不印股數與成本
    print(format_report_text(rep, show_holding_details=sys.stdout.isatty()))
    if send:
        from stock_agents.notify import telegram

        ok = telegram.send(format_telegram(rep))
        print("\n已推播到 Telegram" if ok else "\nTelegram 沒有設定或推播失敗（.env 的 TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID）")

def cmd_holidays(years: list[int]) -> None:
    """下載證交所休市日，讓「下一個交易日」用真的交易日曆"""
    from datetime import date

    from stock_agents import trading_calendar

    if not years:
        today = date.today()
        years = [today.year, today.year + 1]
    for y in years:
        try:
            hol = trading_calendar.fetch_year(y)
            trading_calendar.save_year(y, hol)
            print(f"{y} 年：{len(hol)} 個平日休市日，已存到 {trading_calendar.holiday_path()}")
        except Exception as e:
            print(f"{y} 年：下載失敗（{e}）")
    print("目前有日曆的年份：" + (", ".join(map(str, trading_calendar.known_years())) or "沒有"))


def cmd_portfolio() -> None:
    """檢查持股匯出檔讀得對不對（只在本機顯示）"""
    from stock_agents.portfolio import find_export, load_holdings

    path = find_export()
    holdings, note = load_holdings()
    if note:
        print(note)
        return
    print(f"讀取：{path.name}，共 {len(holdings)} 檔")
    for h in holdings:
        cost = f"，成本 {h.cost:g}" if h.cost is not None else "，沒有成本欄位"
        print(f"  {h.stock_id} {h.name}".rstrip() + f"：{h.shares:,} 股{cost}")


def cmd_universe(args) -> None:
    """顯示或修改選股範圍（存成個人設定檔，不動 config.yaml）"""
    from stock_agents import universe

    changes = {}
    current = universe.universe_config()
    if args.groups is not None:
        changes["groups"] = [g.strip() for g in args.groups.split(",") if g.strip()]
    if args.add or args.remove:
        custom = list(current.get("custom") or [])
        custom += [c.strip() for c in (args.add or "").split(",") if c.strip()]
        drop = {c.strip() for c in (args.remove or "").split(",") if c.strip()}
        changes["custom"] = [c for c in custom if c not in drop]
    if args.max_daily is not None:
        changes["max_daily"] = args.max_daily
    if args.llm is not None:
        changes["use_llm"] = args.llm == "on"
    if changes:
        try:
            universe.save_settings(changes)
        except ValueError as e:
            print(f"沒有儲存：{e}")
            sys.exit(1)
        print(f"已儲存到 {universe.settings_path().name}\n")
    print(universe.describe())


def cmd_paper_run(stock_ids: list[str]) -> None:
    _require_credentials()
    from stock_agents.execution import paper_trading
    from stock_agents.notify import telegram

    report = paper_trading.run_daily(stock_ids)
    print("\n" + "=" * 56)
    print(report.to_message())
    print("=" * 56)
    if telegram.send(report.to_message()):
        print("（已推播 Telegram）")
    else:
        print("（Telegram 未設定或推播失敗，僅顯示於終端）")


def cmd_paper_status() -> None:
    from stock_agents.execution import paper_trading

    s = paper_trading.status()
    print(f"初始資金: {s['initial_capital']:,.0f}")
    print(f"目前權益: {s['equity']:,.0f}（現金 {s['cash']:,.0f}）")
    print(f"累計報酬: {s['return_pct']:+.2f}%")
    if s["positions"]:
        print("持倉:")
        for p in s["positions"]:
            print(f"  {p}")
    else:
        print("持倉: 無")
    trades = s["trades"]
    if not trades.empty:
        print(f"\n最近交易（共 {len(trades)} 筆）:")
        for _, t in trades.head(10).iterrows():
            pnl = f"損益 {t['pnl']:+,.0f}" if t["pnl"] == t["pnl"] and t["pnl"] is not None else ""
            print(f"  {t['executed_at'][:10]} {t['action']} {t['stock_id']} "
                  f"{t['shares']:,}股 @{t['price']:.1f} {pnl}（{t['reason']}）")


def cmd_signal(stock_ids: list[str]) -> None:
    from stock_agents.data.indicators import compute_indicators
    from stock_agents.db import database
    import pandas as pd

    from stock_agents.signals import compute_signal, format_signal_text
    from stock_agents.universe import is_etf, select_daily, universe_config

    def load(table: str, sid: str):
        try:
            return database.load_dataframe(table, sid)
        except Exception:  # 還沒抓過資料時資料表不存在
            return pd.DataFrame()

    market = load("market_index", "TAIEX")
    today = pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None).normalize()
    if not market.empty:
        from stock_agents.signals import market_regime

        regime = market_regime(market, today)
        print(f"大盤：{regime.label}（{regime.reason}）\n")
    else:
        print("大盤：沒有資料，未套用大盤濾網（執行 fetch 會一起抓）\n")

    signals = []
    for sid in stock_ids:
        price = load("daily_price", sid)
        if price.empty:
            print(f"{sid}：資料庫沒有資料，請先執行 python main.py fetch {sid}\n")
            continue
        chips = load("institutional_investors", sid)
        sig = compute_signal(sid, compute_indicators(price), chips_df=chips, today=today,
                             market_df=market if not market.empty else None, etf=is_etf(sid))
        signals.append(sig)

    selection = select_daily(signals)
    if selection.featured:
        print("【有參考買點】")
        for sig in selection.featured:
            print(format_signal_text(sig))
            print()
    if selection.dropped_for_cap:
        print(f"（另有 {selection.dropped_for_cap} 檔有買點，超過每日 {universe_config()['max_daily']} 檔上限，列在下方觀望）\n")
    if selection.others:
        print("【觀望】")
        for sig in selection.others:
            print(format_signal_text(sig))
            print()
    print("⚠️ 僅供參考，不是投資建議；系統不會幫你下單。")


def resolve_targets(args) -> list[str]:
    if args.all:
        if args.command in ("fetch", "signal", "backtest-signals"):
            from stock_agents.universe import members

            return [m.stock_id for m in members()]   # 選股範圍 + watchlist
        return [str(s) for s in CONFIG["watchlist"]]
    if not args.stock_id:
        print("請指定股票代號或 --all")
        sys.exit(1)
    return [args.stock_id]


def main() -> None:
    parser = argparse.ArgumentParser(description="多 Agent 台股投資決策系統")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="抓取股票資料")
    p_fetch.add_argument("stock_id", nargs="?", help="股票代號，如 2330")
    p_fetch.add_argument("--all", action="store_true", help="抓選股範圍與 watchlist 全部")

    p_pkg = sub.add_parser("package", help="顯示分析資料包")
    p_pkg.add_argument("stock_id", help="股票代號")

    p_sig = sub.add_parser("signal", help="每日訊號（純程式，免 LLM）")
    p_sig.add_argument("stock_id", nargs="?", help="股票代號")
    p_sig.add_argument("--all", action="store_true", help="選股範圍全部")

    p_ana = sub.add_parser("analyze", help="技術面分析")
    p_ana.add_argument("stock_id", nargs="?", help="股票代號")
    p_ana.add_argument("--all", action="store_true", help="分析 watchlist 全部")

    p_cou = sub.add_parser("council", help="完整多 Agent 決策流程")
    p_cou.add_argument("stock_id", nargs="?", help="股票代號")
    p_cou.add_argument("--all", action="store_true", help="跑 watchlist 全部")

    p_bt = sub.add_parser("backtest", help="歷史回測")
    p_bt.add_argument("stock_id", help="股票代號")
    p_bt.add_argument("--strategy", choices=["rule", "llm"], default="rule", help="rule=均線基準（免費）；llm=技術面分析師")
    p_bt.add_argument("--months", type=int, default=24, help="回測期間（月），預設 24")
    p_bt.add_argument("--freq", type=int, default=None, help="每幾個交易日決策一次（rule 預設 1、llm 預設 5）")

    p_bts = sub.add_parser("backtest-signals", help="訊號回測，和 0050 含息比較（純程式，免 LLM）")
    p_bts.add_argument("stock_id", nargs="?", help="股票代號（省略等同 --all）")
    p_bts.add_argument("--all", action="store_true", help="選股範圍全部")
    p_bts.add_argument("--months", type=int, default=None, help="回測期間（月），預設看 config 的 backtest_signals.months")

    p_rep = sub.add_parser("report", help="每日訊號報告（白話理由一天一次 AI 呼叫，失敗會退回模板）")
    p_rep.add_argument("--no-llm", action="store_true", help="不呼叫 AI，理由全部用程式模板")
    p_rep.add_argument("--no-backtest", action="store_true", help="不跑回測（報告會提醒沒有回測）")
    p_rep.add_argument("--send", action="store_true", help="另外推播摘要到 Telegram（不含持股明細）")

    p_hol = sub.add_parser("holidays", help="下載證交所休市日（訊號的有效日期要用）")
    p_hol.add_argument("years", nargs="*", type=int, help="西元年份，省略表示今年和明年")

    sub.add_parser("portfolio", help="檢查持股匯出檔（portfolio/ 資料夾）讀得對不對")

    p_uni = sub.add_parser("universe", help="顯示或修改選股範圍、每日檔數上限、要不要用 AI 寫理由")
    p_uni.add_argument("--groups", help="要用的組別，逗號分隔，例如 large_cap,etf,custom")
    p_uni.add_argument("--add", help="加入自選代號，逗號分隔，例如 2603,00878")
    p_uni.add_argument("--remove", help="移除自選代號，逗號分隔")
    p_uni.add_argument("--max-daily", type=int, help="每天最多列出幾檔有買點的股票（1～50）")
    p_uni.add_argument("--llm", choices=["on", "off"], help="每日報告要不要呼叫 AI 寫白話理由")

    p_paper = sub.add_parser("paper", help="模擬交易")
    paper_sub = p_paper.add_subparsers(dest="paper_command", required=True)
    p_pr = paper_sub.add_parser("run", help="跑一次模擬交易循環")
    p_pr.add_argument("stock_id", nargs="?", help="股票代號（省略等同 --all）")
    p_pr.add_argument("--all", action="store_true", help="跑 watchlist 全部")
    paper_sub.add_parser("status", help="模擬帳戶現況")

    args = parser.parse_args()
    if args.command == "fetch":
        cmd_fetch(resolve_targets(args))
    elif args.command == "package":
        cmd_package(args.stock_id)
    elif args.command == "signal":
        cmd_signal(resolve_targets(args))
    elif args.command == "analyze":
        cmd_analyze(resolve_targets(args))
    elif args.command == "council":
        cmd_council(resolve_targets(args))
    elif args.command == "backtest":
        cmd_backtest(args.stock_id, args.strategy, args.months, args.freq)
    elif args.command == "backtest-signals":
        if not args.stock_id:
            args.all = True
        cmd_backtest_signals(resolve_targets(args), args.months, subset=not args.all)
    elif args.command == "report":
        from stock_agents.universe import members

        from stock_agents.universe import report_uses_llm

        cmd_report([m.stock_id for m in members()], report_uses_llm() and not args.no_llm,
                   not args.no_backtest, args.send)
    elif args.command == "universe":
        cmd_universe(args)
    elif args.command == "portfolio":
        cmd_portfolio()
    elif args.command == "holidays":
        cmd_holidays(args.years)
    elif args.command == "paper":
        if args.paper_command == "run":
            targets = [args.stock_id] if args.stock_id else [str(s) for s in CONFIG["watchlist"]]
            cmd_paper_run(targets)
        else:
            cmd_paper_status()


if __name__ == "__main__":
    main()
