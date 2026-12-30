"""持股匯入（C2）：假匯出檔、警戒價只升不降、持股資料不進 LLM／推播／日誌"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import pytest

from stock_agents import llm, portfolio
from stock_agents.portfolio import Holding, StopInfo
from stock_agents.report import daily
from stock_agents.signals.engine import Signal
from tests.test_report import FakeBackend, backtest, bear, bull

CSV = """元大證券 庫存明細,,,,
股票代號,股票名稱,庫存股數,成本均價,市值
2317 鴻海,鴻海,"1,030",205.5,"203,940"
0050,元大台灣50,500,180,"95,000"
2330,台積電,0,600,0
2317,鴻海,30,210,"5,940"
合計,,,,"305,000"
"""


def cfg(tmp_path, **kw):
    return {**portfolio.DEFAULTS, "folder": str(tmp_path), **kw}


@pytest.fixture(autouse=True)
def reset_backend():
    llm.set_backend(None)
    yield
    llm.set_backend(None)


# ---------------------------------------------------------------- 讀檔

def test_read_utf8_csv_with_title_row_and_merging(tmp_path):
    p = tmp_path / "export.csv"
    p.write_text(CSV, encoding="utf-8-sig")
    hs = {h.stock_id: h for h in portfolio.read_export(p, cfg(tmp_path))}
    assert set(hs) == {"2317", "0050"}            # 0 股的 2330 與合計列略過
    assert hs["2317"].shares == 1060               # 兩列相加
    assert hs["2317"].cost == round((205.5 * 1030 + 210 * 30) / 1060, 2)
    assert hs["0050"].name == "元大台灣50"


def test_read_big5_csv(tmp_path):
    p = tmp_path / "export.csv"
    p.write_bytes(CSV.encode("cp950"))
    assert {h.stock_id for h in portfolio.read_export(p, cfg(tmp_path))} == {"2317", "0050"}


def test_read_excel(tmp_path):
    p = tmp_path / "export.xlsx"
    pd.DataFrame({"代號": ["2330", "2454"], "現股庫存": [100, 2000], "平均成本": [580.0, 1200.0]}).to_excel(p, index=False)
    hs = portfolio.read_export(p, cfg(tmp_path))
    assert [(h.stock_id, h.shares, h.cost) for h in hs] == [("2330", 100, 580.0), ("2454", 2000, 1200.0)]


def test_custom_column_mapping(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("商品,持有,買價\n2603,1000,150\n", encoding="utf-8")
    with pytest.raises(ValueError, match="portfolio.columns"):
        portfolio.read_export(p, cfg(tmp_path))
    hs = portfolio.read_export(p, cfg(tmp_path, columns={"stock_id": "商品", "shares": "持有", "cost": "買價"}))
    assert hs[0].stock_id == "2603" and hs[0].shares == 1000 and hs[0].cost == 150


def test_find_newest_export_and_missing_note(tmp_path):
    assert portfolio.load_holdings(cfg(tmp_path))[1].startswith("沒有找到")
    old = tmp_path / "a.csv"
    old.write_text("代號,股數\n2330,1\n", encoding="utf-8")
    new = tmp_path / "b.csv"
    new.write_text("代號,股數\n2454,2\n", encoding="utf-8")
    t = time.time()
    os.utime(old, (t - 100, t - 100))
    os.utime(new, (t, t))
    hs, note = portfolio.load_holdings(cfg(tmp_path))
    assert note is None and hs[0].stock_id == "2454"


# ---------------------------------------------------------------- 警戒價

def sig(sid, stop, close=100.0, date="2026-12-11"):
    return Signal(sid, date, close, "neutral", stop_loss=stop)


def test_stop_recorded_then_only_moves_up(temp_db):
    h = [Holding("2317", 1000)]
    first = portfolio.update_stops(h, {"2317": sig("2317", 190, date="2026-12-10")})["2317"]
    assert first.price == 190 and first.source == "recorded" and first.since == "2026-12-10"
    up = portfolio.update_stops(h, {"2317": sig("2317", 195)})["2317"]
    assert up.price == 195
    down = portfolio.update_stops(h, {"2317": sig("2317", 170)})["2317"]
    assert down.price == 195 and down.since == "2026-12-10"   # 支撐下移不跟著往下


def test_trailing_can_be_turned_off(temp_db):
    h = [Holding("2317", 1000)]
    c = {**portfolio.DEFAULTS, "trailing_stop": False}
    portfolio.update_stops(h, {"2317": sig("2317", 190)}, c)
    assert portfolio.update_stops(h, {"2317": sig("2317", 200)}, c)["2317"].price == 190


def test_user_stop_wins_and_sold_stock_is_forgotten(temp_db):
    c = {**portfolio.DEFAULTS, "stops": {"2317": 200}}
    got = portfolio.update_stops([Holding("2317", 1), Holding("0050", 1)],
                                 {"2317": sig("2317", 150), "0050": sig("0050", 170)}, c)
    assert got["2317"] == StopInfo(200.0, "user", None)
    portfolio.update_stops([], {}, c)                       # 全部賣掉
    again = portfolio.update_stops([Holding("0050", 1)], {"0050": sig("0050", 160)}, c)
    assert again["0050"].price == 160                        # 重新記錄，不沿用舊的 170


def test_no_stop_shows_not_set(temp_db):
    got = portfolio.update_stops([Holding("2317", 1)], {})["2317"]
    assert got.price is None and got.label == "未設定停損"


# ---------------------------------------------------------------- 報告與隱私

HOLD = Holding("2317", 1060, 205.6, "鴻海")


def holding_report(stop=StopInfo(200.0, "user", None), use_llm=False):
    return daily.build_daily_report([bull(), bear("2317")], holdings=[HOLD], stops={"2317": stop},
                                    backtest=backtest(beat=True), use_llm=use_llm)


def test_holding_card_alert_wording():
    text = daily.format_report_text(holding_report())
    assert "【你手上的股票】" in text
    assert "持有 1,060 股，成本 205.6" in text
    assert "收盤 198 低於你設定的警戒價 200（2026-12-11 資料；依收盤確認的規則，隔天開盤出場）" in text
    assert "明天不一定能按這個價位賣出，是否出場由你決定" in text
    assert "目前評分偏空" in text and "轉為偏空" not in text


def test_bearish_only_holding_has_no_price_hint():
    # 收盤 198 高於警戒價 150：只因為目前評分偏空而警示，不能寫「按這個價位賣出」（dots 12/18 第 1 點）
    rep = holding_report(stop=StopInfo(150.0, "user", None))
    text = daily.format_report_text(rep)
    assert "低於你設定的警戒價" not in text
    assert "你設定的警戒價 150，未觸發價格警示" in text
    assert "🔔 目前評分偏空" in text
    assert "明天不一定能按這個價位賣出" not in text
    tg = daily.format_telegram(rep)
    assert "持股警示：2317（目前評分偏空）" in tg
    assert "1060" not in tg and "205.6" not in tg


def test_bearish_two_days_in_a_row_same_wording():
    first = daily.format_report_text(holding_report(stop=StopInfo(150.0, "user", None)))
    second = daily.format_report_text(holding_report(stop=StopInfo(150.0, "user", None)))
    assert "轉為" not in first and "轉為" not in second


def test_alert_reasons_both():
    rep = holding_report()
    assert rep.holdings[0].alert_reasons == ["收盤跌破警戒價", "目前評分偏空"]


def test_holding_card_without_stop():
    text = daily.format_report_text(holding_report(stop=StopInfo(None, "none", None)))
    assert "未設定警戒價" in text
    assert "明天不一定能按這個價位賣出" not in text


def test_stale_holding_is_not_a_current_alert():
    # 報告是 12/18 的；持股 2317 的行情停在 12/14：不能當成本期警示（dots 12/18 第 2 點）
    import dataclasses

    fresh = bull("2308", date="2026-12-18")
    old = dataclasses.replace(bear("2317"), date="2026-12-14")
    rep = daily.build_daily_report([fresh, old], holdings=[HOLD], stops={"2317": StopInfo(200.0, "user", None)},
                                   backtest=backtest(beat=True), use_llm=False)
    c = rep.holdings[0]
    assert c.stale and not c.alert
    text = daily.format_report_text(rep)
    assert "行情停在 2026-12-14，最新狀態未確認" in text
    assert "不是今天的警示" in text
    assert "隔天開盤出場" not in text.split("【有參考買點】")[0]
    tg = daily.format_telegram(rep)
    assert "持股警示" not in tg and "1 檔持股因缺資料或行情過期沒有檢查" in tg


def test_holding_without_prices_is_listed_unchecked():
    # 持股 A（2317）有行情且警示，B（2454）完全沒有 K 線（dots 12/24）
    b = Holding("2454", 300, 1200.0, "聯發科")
    rep = daily.build_daily_report([bull(), bear("2317")], holdings=[HOLD, b],
                                   stops={"2317": StopInfo(200.0, "user", None)},
                                   backtest=backtest(beat=True), use_llm=False,
                                   missing_reasons={"2454": "讀取資料庫失敗：OperationalError"})
    text = daily.format_report_text(rep)
    assert "2454 聯發科｜缺行情，未檢查警戒價（讀取資料庫失敗：OperationalError）" in text
    tg = daily.format_telegram(rep)
    assert "持股警示：2317" in tg
    assert "1 檔持股因缺資料或行情過期沒有檢查" in tg
    for secret in ("2454", "300", "1200"):
        assert secret not in tg


def test_all_holdings_without_prices():
    rep = daily.build_daily_report([bull()], holdings=[HOLD], backtest=backtest(beat=True), use_llm=False)
    assert [u.holding.stock_id for u in rep.unchecked] == ["2317"]
    assert "1 檔持股因缺資料或行情過期沒有檢查" in daily.format_telegram(rep)


def test_holdings_kept_out_of_llm_telegram_and_logs():
    backend = FakeBackend({"2308": "站上月線"})
    llm.set_backend(backend)
    rep = holding_report(use_llm=True)
    prompt = backend.calls[0]
    assert "2317" not in prompt and "1060" not in prompt and "205.6" not in prompt
    tg = daily.format_telegram(rep)
    assert "持股警示：2317" in tg
    for secret in ("1,060", "1060", "205.6"):
        assert secret not in tg
    log = daily.format_report_text(rep, show_holding_details=False)
    for secret in ("1,060", "1060", "205.6"):
        assert secret not in log
    assert "不寫進日誌" in log


def test_report_cli_with_fake_export(temp_db, tmp_path, capsys, monkeypatch):
    import main
    from stock_agents.db import database
    from tests.conftest import make_price_df

    rng = np.random.default_rng(11)
    for sid in ("1101", "2317"):
        closes = 100 * np.cumprod(1 + rng.normal(0.0, 0.015, 200))
        database.save_dataframe(make_price_df(closes, stock_id=sid, volume=2_000_000), "daily_price", sid)
    folder = tmp_path / "pf"
    folder.mkdir()
    (folder / "export.csv").write_text("股票代號,庫存股數,成本均價\n2317,4321,98.76\n", encoding="utf-8")
    monkeypatch.setitem(main.CONFIG, "portfolio", {"folder": str(folder)})
    main.cmd_report(["1101"], use_llm=False, with_backtest=False, send=False)
    out = capsys.readouterr().out
    assert "【你手上的股票】" in out and "2317" in out
    assert "4321" not in out and "4,321" not in out and "98.76" not in out   # capsys 不是終端機 = 日誌
    main.cmd_portfolio()
    assert "2317：4,321 股，成本 98.76" in capsys.readouterr().out


# ---------------------------------------------------------------- 匯入快照與成本合併（dots 在 #21 的複查）

def write_export(folder, text):
    folder.mkdir(exist_ok=True)
    (folder / "export.csv").write_text(text, encoding="utf-8")


def run_report(main, capsys):
    main.cmd_report(["1101"], use_llm=False, with_backtest=False, send=False)
    return capsys.readouterr().out


def stored_stops():
    import sqlite3

    conn = sqlite3.connect(portfolio._db_path())
    try:
        return {r[0]: r[1] for r in conn.execute("SELECT stock_id, baseline FROM holding_stops")}
    finally:
        conn.close()


def report_env(temp_db, tmp_path, monkeypatch):
    import main
    from stock_agents.db import database
    from tests.conftest import make_price_df

    rng = np.random.default_rng(11)
    closes = 100 * np.cumprod(1 + rng.normal(0.0, 0.015, 200))
    database.save_dataframe(make_price_df(closes, stock_id="1101", volume=2_000_000), "daily_price", "1101")
    folder = tmp_path / "pf"
    monkeypatch.setitem(main.CONFIG, "portfolio", {"folder": str(folder)})
    return main, folder


def test_empty_snapshot_clears_old_stop_then_new_one_recorded(temp_db, tmp_path, capsys, monkeypatch):
    main, folder = report_env(temp_db, tmp_path, monkeypatch)
    portfolio.update_stops([Holding("2317", 1000)], {"2317": sig("2317", 170)})
    assert stored_stops() == {"2317": 170}
    write_export(folder, "股票代號,庫存股數,成本均價\n")          # 確認全部賣光的空庫存
    run_report(main, capsys)
    assert stored_stops() == {}
    got = portfolio.update_stops([Holding("2317", 1000)], {"2317": sig("2317", 160)})   # 同代號買回
    assert got["2317"].price == 160


def test_partial_or_failed_import_keeps_old_stop(temp_db, tmp_path, capsys, monkeypatch):
    main, folder = report_env(temp_db, tmp_path, monkeypatch)
    portfolio.update_stops([Holding("2317", 1000)], {"2317": sig("2317", 170)})
    write_export(folder, "股票代號,庫存股數,成本均價\n2317,讀不懂,100\n")
    out = run_report(main, capsys)
    assert stored_stops() == {"2317": 170} and "讀不懂" in out
    (folder / "export.csv").unlink()                                 # 沒有檔案
    run_report(main, capsys)
    assert stored_stops() == {"2317": 170}


@pytest.mark.parametrize("rows", [["2317,100,100", "2317,900,"], ["2317,900,", "2317,100,100"]])
def test_cost_incomplete_regardless_of_order(tmp_path, rows):
    write_export(tmp_path, "股票代號,庫存股數,成本均價\n" + "\n".join(rows) + "\n")
    [h] = portfolio.read_export(tmp_path / "export.csv")
    assert h.shares == 1000 and h.cost is None and h.cost_incomplete
    assert daily.cost_text(h) == "，成本資料不完整"


def test_cost_weighted_average_same_in_any_order(tmp_path):
    rows = ["2317,100,101.11", "2317,250,99.99", "2317,650,100.55"]
    costs = []
    for order in (rows, rows[::-1], [rows[1], rows[2], rows[0]]):
        write_export(tmp_path, "股票代號,庫存股數,成本均價\n" + "\n".join(order) + "\n")
        [h] = portfolio.read_export(tmp_path / "export.csv")
        costs.append(h.cost)
    assert len(set(costs)) == 1
    assert costs[0] == round((100 * 101.11 + 250 * 99.99 + 650 * 100.55) / 1000, 2)


def test_collect_signals_tells_read_failure_from_no_data(temp_db, monkeypatch):
    from stock_agents.db import database
    from tests.conftest import make_price_df

    rng = np.random.default_rng(3)
    database.save_dataframe(make_price_df(100 * np.cumprod(1 + rng.normal(0, 0.01, 120)), stock_id="1101"),
                            "daily_price", "1101")
    real = database.load_dataframe

    def flaky(table, sid):
        if sid == "2454":
            raise RuntimeError("disk I/O error")
        return real(table, sid)

    monkeypatch.setattr(database, "load_dataframe", flaky)
    signals, _, missing = daily.collect_signals(["1101", "2317", "2454"], today="2026-12-18")
    assert [s.stock_id for s in signals] == ["1101"]
    assert missing == ["2317", "2454"]
    assert missing.reasons["2317"] == "本機沒有這檔的 K 線"
    assert missing.reasons["2454"].startswith("讀取資料庫失敗")
