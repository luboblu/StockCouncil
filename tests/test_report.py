"""每日報告（C1）：白話理由的白名單與檢查、LLM 失敗退回模板、三個介面提醒一致"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from stock_agents import llm
from stock_agents.report import daily, explain
from stock_agents.signals.engine import STOP_RULE, Rule, Signal


def bull(sid="2308", **kw):
    base = dict(stock_id=sid, date="2026-12-11", close=418.0, stance="bullish", score=4,
                rules=[Rule("close_vs_ma20", 1, "收盤 418 站上 20 日均線 410"),
                       Rule("ma20_vs_ma60", 1, "20 日均線 410 高於 60 日均線 395"),
                       Rule("macd_hist", -1, "MACD 動能轉弱")],
                buy_zone=(405.0, 412.0), sell_zone=(445.0, 455.0), stop_loss=392.0,
                valid_until="2026-12-14", avg_volume_lots=3000)
    base.update(kw)
    return Signal(**base)


def bear(sid="2317"):
    return Signal(sid, "2026-12-11", 198.0, "bearish", score=-4,
                  rules=[Rule("close_vs_ma60", -1, "收盤在 60 日均線之下，長期趨勢偏弱"),
                         Rule("macd_hist", -1, "MACD 動能轉弱")],
                  sell_zone=(215.0, 220.0), stop_loss=190.0, valid_until="2026-12-14",
                  no_buy_reasons=["狀態是偏空，不是偏多"])


def backtest(comparable=True, beat=False, exploratory=False, n=40, up=24):
    period = SimpleNamespace(start="2024-01-02", end="2025-08-29", freq_by_stock={"2308": (n, up)},
                             beat_benchmark=beat)
    return SimpleNamespace(comparable=comparable, comparability_notes=["沒有配息資料"],
                           out_sample=period, in_sample=SimpleNamespace(start="2023-01-02", end="2024-01-01",
                                                                         freq_by_stock={}),
                           exploratory=exploratory, headline="樣本外 …：測試用標題")


class FakeBackend:
    name = "fake"

    def __init__(self, reasons=None, error=None):
        self.reasons, self.error, self.calls = reasons or {}, error, []

    def effective_model(self, model):
        return model

    def parse(self, *, model, system, user_content, schema, max_tokens=4096):
        self.calls.append(user_content)
        if self.error:
            raise self.error
        return schema(reasons=[{"stock_id": k, "reason": v} for k, v in self.reasons.items()])


@pytest.fixture(autouse=True)
def reset_backend():
    llm.set_backend(None)
    yield
    llm.set_backend(None)


# ---------------------------------------------------------------- 白名單與檢查

def test_llm_input_uses_whitelist_only():
    data = json.loads(explain.llm_input([bull(), bear()], {"2308": "台達電"}))
    for item in data:
        assert tuple(item) == explain.WHITELIST
    text = json.dumps(data, ensure_ascii=False)
    for forbidden in ("shares", "cost", "account", "持有", "成本"):
        assert forbidden not in text


def test_holdings_never_reach_llm():
    backend = FakeBackend({"2308": "站上 20 日均線，動能還在"})
    llm.set_backend(backend)
    daily.build_daily_report([bull(), bear()], holdings=["2317"], use_llm=True)
    sent = backend.calls[0]
    assert "holding" not in sent and "持股" not in sent and "你手上" not in sent


@pytest.mark.parametrize("text,why", [
    ("站上月線，一定會漲", "保證"),
    ("站上月線，目標價 500", "數字"),
    ("均線轉弱，偏空看待", "方向"),
    ("很" * 80, "太長"),
    ("", "空白"),
])
def test_check_reason_rejects(text, why):
    assert why in explain.check_reason(bull(), text)


def test_check_reason_accepts_numbers_from_input():
    assert explain.check_reason(bull(), "股價站上 20 日均線，中期排列向上") is None


def test_template_uses_matching_rules():
    assert "站上 20 日均線" in explain.template_reason(bull())
    assert "動能轉弱" in explain.template_reason(bear())


# ---------------------------------------------------------------- LLM 失敗退回模板

def test_llm_error_falls_back_to_template():
    llm.set_backend(FakeBackend(error=llm.LLMError("timeout")))
    exp = explain.explain([bull(), bear()])
    assert set(exp.sources.values()) == {"template"}
    assert "沒有成功" in exp.note


def test_bad_or_missing_reason_falls_back_per_stock():
    llm.set_backend(FakeBackend({"2308": "站上月線，保證大漲"}))   # 2317 沒寫
    exp = explain.explain([bull(), bear()])
    assert exp.sources == {"2308": "template", "2317": "template"}
    assert "2 檔" in exp.note


def test_good_reason_is_used():
    llm.set_backend(FakeBackend({"2308": "股價在近一個月平均成本之上", "2317": "長期趨勢偏弱，動能也轉弱"}))
    exp = explain.explain([bull(), bear()])
    assert exp.sources == {"2308": "llm", "2317": "llm"}
    assert exp.note is None


def test_one_llm_call_per_report():
    backend = FakeBackend({"2308": "站上月線"})
    llm.set_backend(backend)
    daily.build_daily_report([bull("2308"), bull("2454"), bear()], use_llm=True)
    assert len(backend.calls) == 1


# ---------------------------------------------------------------- 卡片內容

def test_card_states_validity_no_chase_and_stop_not_guaranteed():
    rep = daily.build_daily_report([bull()], backtest=backtest(), use_llm=False)
    text = daily.format_report_text(rep)
    assert "只對 2026-12-14 這個交易日有效" in text
    assert "開盤不在 405–412 之間就不買" in text
    assert STOP_RULE in text
    assert "歷史頻率（不是勝率）" in text and "60%" in text


def test_frequency_hidden_when_samples_few():
    rep = daily.build_daily_report([bull()], backtest=backtest(n=12, up=10), use_llm=False, min_samples=30)
    text = daily.format_report_text(rep)
    assert "只有 12 次" in text and "不顯示比例" in text
    assert "83%" not in text


# ---------------------------------------------------------------- 提醒在三個介面一致

@pytest.mark.parametrize("bt,expect", [
    (None, "還沒有回測結果"),
    (backtest(comparable=False), "無法公平比較"),
    (backtest(beat=False), "沒有贏過 0050"),
    (backtest(beat=True, exploratory=True), "探索性"),
])
def test_warnings_identical_across_interfaces(bt, expect):
    rep = daily.build_daily_report([bull(), bear()], backtest=bt, use_llm=False)
    assert any(expect in w for w in rep.warnings)
    cli, tg = daily.format_report_text(rep), daily.format_telegram(rep)
    for w in rep.warnings:
        assert w in cli and w in tg


@pytest.mark.parametrize("bt", [backtest(beat=False, exploratory=True), backtest(beat=True, exploratory=True)])
def test_exploratory_backtest_never_states_verdict(bt):
    rep = daily.build_daily_report([bull()], backtest=bt, use_llm=False)
    for text in (daily.format_report_text(rep), daily.format_telegram(rep)):
        assert "探索性結果，不判定策略是否勝過 0050" in text
        assert "贏過" not in text


def test_no_buy_point_warning():
    rep = daily.build_daily_report([bear()], backtest=backtest(beat=True), use_llm=False)
    assert any("沒有符合條件的參考買點" in w for w in rep.warnings)


def test_llm_fallback_note_shown_everywhere():
    llm.set_backend(FakeBackend(error=llm.LLMError("boom")))
    rep = daily.build_daily_report([bull()], backtest=backtest(beat=True), use_llm=True)
    note = [w for w in rep.warnings if "程式模板" in w]
    assert note
    assert note[0] in daily.format_report_text(rep) and note[0] in daily.format_telegram(rep)


def test_telegram_has_no_holding_details():
    held = bear("2317")
    rep = daily.build_daily_report([bull(), held], holdings=["2317"], backtest=backtest(beat=True), use_llm=False)
    tg = daily.format_telegram(rep)
    assert "持股警示：2317" in tg
    assert "215" not in tg and "190" not in tg      # 持股的價位只在本機報告
    assert "【你手上的股票】" in daily.format_report_text(rep)


def test_dashboard_uses_shared_warnings():
    src = open("dashboard/app.py", encoding="utf-8").read()
    assert "for w in rep.warnings" in src and "build_daily_report" in src


# ---------------------------------------------------------------- CLI

def test_report_cli_without_llm(temp_db, capsys):
    import numpy as np

    import main
    from stock_agents.db import database
    from tests.conftest import make_price_df

    rng = np.random.default_rng(7)
    for sid in ("1101", "1102"):
        closes = 100 * np.cumprod(1 + rng.normal(0.001, 0.015, 200))
        database.save_dataframe(make_price_df(closes, stock_id=sid, volume=2_000_000), "daily_price", sid)
    main.cmd_report(["1101", "1102", "9999"], use_llm=False, with_backtest=False, send=False)
    out = capsys.readouterr().out
    assert "9999：資料庫沒有資料" in out
    assert "📈 StockCouncil 每日訊號" in out
    assert "還沒有回測結果" in out
    assert "白話理由用程式模板" in out
    assert "系統不會幫你下單" in out


def test_warning_when_calendar_missing():
    sig = bull()
    sig.valid_until = None
    rep = daily.build_daily_report([sig], use_llm=False)
    assert any("休市日曆" in w for w in rep.warnings)
    text = daily.format_report_text(rep)
    assert "日期未確認" in text and "None" not in text


def test_stop_rule_same_on_every_interface():
    """dots 在 #19：卡片、Telegram、手冊、回測說明用同一個停損觸發規則（收盤確認）"""
    from pathlib import Path

    from stock_agents.backtest import signal_backtest

    rep = daily.build_daily_report([bull()], use_llm=False)
    assert STOP_RULE in daily.format_report_text(rep)          # CLI 與網頁（共用 card_lines）
    assert "停損看收盤" in daily.format_telegram(rep)
    assert "盤中跌破" not in daily.format_telegram(rep) or "不算" in daily.format_telegram(rep)
    assert "收盤確認" in signal_backtest.__doc__
    guide = (Path(__file__).resolve().parents[1] / "docs" / "BEGINNER_GUIDE.md").read_text(encoding="utf-8")
    assert "收盤跌破停損" in guide and "盤中跌破但收盤站回" in guide


# ---------------------------------------------------------------- AI 理由只能改寫規則（dots 在 #19 的複查）

def neutral_by_market():
    import dataclasses

    s = dataclasses.replace(bull(), stance="neutral", buy_zone=None,
                            no_buy_reasons=["大盤偏空（加權指數低於 60 日均線），偏多降為中性"])
    return s


@pytest.mark.parametrize("sig,text", [
    (bull(), "停損看 418 元"),            # 418 是收盤，不是停損 392
    (bull(), "目標價 412 元"),            # 412 是買進上緣
    (neutral_by_market(), "看多，可以買進"),
])
def test_wrong_price_or_action_falls_back_to_template(sig, text):
    llm.set_backend(FakeBackend({sig.stock_id: text}))
    exp = explain.explain([sig])
    assert exp.sources[sig.stock_id] == "template"
    assert exp.texts[sig.stock_id] == explain.template_reason(sig)


def test_plain_rule_rewrite_is_kept():
    llm.set_backend(FakeBackend({"2308": "站上 20 日均線"}))
    exp = explain.explain([bull()])
    assert exp.sources["2308"] == "llm" and exp.texts["2308"] == "站上 20 日均線"


def test_llm_input_has_no_prices():
    sent = explain.llm_input([bull()])
    for price in ("412", "405", "392", "445", "455"):
        assert price not in sent
