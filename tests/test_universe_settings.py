"""選股範圍設定（C3）：個人設定檔覆蓋 config.yaml、輸入檢查、CLI"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from stock_agents import universe
from stock_agents.config import CONFIG


@pytest.fixture
def settings(tmp_path, monkeypatch):
    path = tmp_path / "universe_settings.json"
    monkeypatch.setitem(CONFIG["universe"], "settings_file", str(path))
    return path


def test_defaults_without_settings(settings):
    cfg = universe.universe_config()
    assert cfg["groups"] == CONFIG["universe"]["groups"]
    assert universe.report_uses_llm() is True


def test_save_overrides_config(settings):
    universe.save_settings({"groups": ["etf"], "max_daily": 5, "use_llm": False})
    cfg = universe.universe_config()
    assert cfg["groups"] == ["etf"] and cfg["max_daily"] == 5
    assert universe.report_uses_llm() is False
    ids = [m.stock_id for m in universe.members()]
    assert "0050" in ids and "2382" not in ids          # 大型股沒勾就不含（watchlist 另外列入）


def test_custom_codes_turn_on_custom_group(settings):
    universe.save_settings({"groups": ["etf"], "custom": ["2603", " 00878 "]})
    cfg = universe.universe_config()
    assert cfg["custom"] == ["2603", "00878"] and "custom" in cfg["groups"]
    assert {"2603", "00878"} <= {m.stock_id for m in universe.members()}


@pytest.mark.parametrize("bad,msg", [
    ({"groups": ["meme"]}, "不認得的組別"),
    ({"custom": ["台積電"]}, "代號格式不對"),
    ({"max_daily": 0}, "1～50"),
    ({"max_daily": 99}, "1～50"),
])
def test_invalid_settings_rejected(settings, bad, msg):
    with pytest.raises(ValueError, match=msg):
        universe.save_settings(bad)
    assert not settings.exists()


def test_broken_settings_file_ignored(settings):
    settings.write_text("{not json", encoding="utf-8")
    assert universe.universe_config()["groups"] == CONFIG["universe"]["groups"]


def test_universe_cli(settings, capsys):
    import main

    args = SimpleNamespace(groups="large_cap,custom", add="2603,00878", remove=None, max_daily=8, llm="off")
    main.cmd_universe(args)
    out = capsys.readouterr().out
    assert "已儲存" in out and "☑ 自選（custom）：2603, 00878" in out and "最多列出 8 檔" in out
    assert json.loads(settings.read_text(encoding="utf-8"))["use_llm"] is False
    main.cmd_universe(SimpleNamespace(groups=None, add=None, remove="2603", max_daily=None, llm=None))
    assert universe.universe_config()["custom"] == ["00878"]
    with pytest.raises(SystemExit):
        main.cmd_universe(SimpleNamespace(groups="nope", add=None, remove=None, max_daily=None, llm=None))
