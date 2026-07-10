"""回測績效指標：年化報酬、最大回撤、勝率、Sharpe、vs 0050"""
from __future__ import annotations

import math

import pandas as pd

from stock_agents.backtest.engine import BacktestResult

TRADING_DAYS = 252


def compute_metrics(result: BacktestResult, benchmark: pd.DataFrame | None = None) -> dict:
    eq = result.equity_curve
    equity = eq["equity"]
    initial = float(equity.iloc[0])
    final = float(equity.iloc[-1])
    n_days = len(eq)

    total_return = final / initial - 1
    years = n_days / TRADING_DAYS
    cagr = (final / initial) ** (1 / years) - 1 if years > 0 else 0.0

    # 最大回撤
    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    max_drawdown = float(drawdown.min())

    # Sharpe（日報酬年化，rf = 0）
    daily_ret = equity.pct_change().dropna()
    sharpe = 0.0
    if len(daily_ret) > 1 and daily_ret.std() > 0:
        sharpe = float(daily_ret.mean() / daily_ret.std() * math.sqrt(TRADING_DAYS))

    # 交易統計
    wins = [t for t in result.trades if t.pnl > 0]
    win_rate = len(wins) / len(result.trades) if result.trades else None
    avg_win = sum(t.pnl for t in wins) / len(wins) if wins else 0.0
    losses = [t for t in result.trades if t.pnl <= 0]
    avg_loss = sum(t.pnl for t in losses) / len(losses) if losses else 0.0

    metrics = {
        "total_return_pct": round(total_return * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "max_drawdown_pct": round(max_drawdown * 100, 2),
        "sharpe": round(sharpe, 2),
        "n_trades": len(result.trades),
        "win_rate_pct": round(win_rate * 100, 1) if win_rate is not None else None,
        "avg_win": round(avg_win, 0),
        "avg_loss": round(avg_loss, 0),
        "final_equity": round(final, 0),
    }

    # 對比大盤（加權報酬指數，同期間買進持有）
    if benchmark is not None and not benchmark.empty:
        bm = benchmark.copy()
        bm["date"] = pd.to_datetime(bm["date"])
        bm = bm[(bm["date"] >= eq["date"].min()) & (bm["date"] <= eq["date"].max())].sort_values("date")
        if len(bm) > 1:
            bm_return = float(bm["close"].iloc[-1]) / float(bm["close"].iloc[0]) - 1
            metrics["benchmark_return_pct"] = round(bm_return * 100, 2)
            metrics["excess_return_pct"] = round((total_return - bm_return) * 100, 2)

    return metrics


def format_report(result: BacktestResult) -> str:
    m = result.metrics
    lines = [
        f"策略: {result.strategy}   標的: {result.stock_id}   期間: {result.start} ~ {result.end}",
        f"決策次數: {result.decisions}   交易次數: {m['n_trades']}",
        "-" * 56,
        f"總報酬:     {m['total_return_pct']:+.2f}%",
        f"年化報酬:   {m['cagr_pct']:+.2f}%",
        f"最大回撤:   {m['max_drawdown_pct']:.2f}%",
        f"Sharpe:     {m['sharpe']:.2f}",
        f"勝率:       {m['win_rate_pct']}%" if m["win_rate_pct"] is not None else "勝率:       —（無交易）",
        f"平均獲利/虧損: {m['avg_win']:+,.0f} / {m['avg_loss']:+,.0f}",
        f"期末權益:   {m['final_equity']:,.0f}",
    ]
    if "benchmark_return_pct" in m:
        lines += [
            "-" * 56,
            f"同期大盤（加權報酬指數）: {m['benchmark_return_pct']:+.2f}%",
            f"超額報酬:                 {m['excess_return_pct']:+.2f}%",
        ]
    if result.trades:
        lines.append("-" * 56)
        lines.append("交易明細:")
        for t in result.trades:
            lines.append(
                f"  {t.entry_date} 買 {t.shares:,}股 @{t.entry_price:.1f} → "
                f"{t.exit_date} 出 @{t.exit_price:.1f}  損益 {t.pnl:+,.0f}（{t.exit_reason}）"
            )
    return "\n".join(lines)
