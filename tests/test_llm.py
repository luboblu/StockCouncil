"""LLM 後端：用假的 claude CLI 測試，不需網路、訂閱或 API 金鑰"""
import json
import sys
from pathlib import Path

import pytest

from stock_agents import llm
from stock_agents.agents.schema import TechnicalReport
from stock_agents.config import CONFIG

FAKE_CLI = str(Path(__file__).with_name("fake_claude.py"))

GOOD_REPORT = {
    "score": 40, "confidence": 0.6, "summary": "站上月線，偏多",
    "reasons": ["收盤 105 站上 20MA 100"], "trend": "bullish",
    "entry_price": 104.0, "stop_loss": 98.0, "take_profit": 118.0, "timeframe": "weeks",
}


def cli_result(structured=GOOD_REPORT, **extra):
    payload = {"type": "result", "subtype": "success", "is_error": False, "result": "", "structured_output": structured}
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    """回傳 (backend, 讀紀錄的函式)；預設回傳一份合格的技術面報告"""
    log = tmp_path / "call.json"
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    monkeypatch.setenv("FAKE_CLAUDE_STDOUT", cli_result())
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    backend = llm.ClaudeCliBackend(cli_path=FAKE_CLI, timeout_seconds=10)
    return backend, lambda: json.loads(log.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def reset_backend():
    llm.set_backend(None)
    yield
    llm.set_backend(None)


def call(backend, schema=TechnicalReport):
    return backend.parse(model="claude-sonnet-5", system="你是分析師", user_content="請分析 2330", schema=schema)


def test_cli_returns_validated_report(fake_cli):
    backend, read_log = fake_cli
    report = call(backend)
    assert isinstance(report, TechnicalReport)
    assert report.trend == "bullish"
    assert report.stop_loss == 98.0


def test_cli_is_sandboxed_and_uses_subscription(fake_cli):
    backend, read_log = fake_cli
    call(backend)
    log = read_log()
    argv = log["argv"]
    assert argv[0] == "-p"
    assert argv[argv.index("--output-format") + 1] == "json"
    assert argv[argv.index("--tools") + 1] == ""          # 不開任何工具
    assert "--strict-mcp-config" in argv
    assert "--no-session-persistence" in argv
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5"
    assert argv[argv.index("--system-prompt") + 1] == "你是分析師"
    schema = json.loads(argv[argv.index("--json-schema") + 1])
    assert "trend" in schema["properties"]
    assert log["stdin"] == "請分析 2330"                    # 內容走 stdin，不受命令列長度限制
    assert log["has_api_key"] is False                      # 不把 API 金鑰交給 CLI
    assert "stockcouncil-llm-" in log["cwd"]                 # 在空的暫存資料夾執行


def test_cli_model_override(fake_cli):
    backend, read_log = fake_cli
    backend.cli_model = "sonnet"
    call(backend)
    argv = read_log()["argv"]
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert backend.effective_model("claude-sonnet-5") == "sonnet"


@pytest.mark.parametrize(
    "stdout, exit_code, why",
    [
        (cli_result(is_error=True, result="usage limit reached"), 1, "CLI 回報錯誤"),
        (cli_result(subtype="error_max_turns"), 0, "非 success"),
        (cli_result(structured=None), 0, "沒有 structured_output"),
        (cli_result(structured={"score": 999}), 0, "格式不符"),
        ("not json at all", 0, "輸出不是 JSON"),
        ("", 2, "結束碼非 0 且沒輸出"),
    ],
)
def test_cli_failures_raise_llm_error(fake_cli, monkeypatch, stdout, exit_code, why):
    backend, _ = fake_cli
    monkeypatch.setenv("FAKE_CLAUDE_STDOUT", stdout)
    monkeypatch.setenv("FAKE_CLAUDE_EXIT", str(exit_code))
    with pytest.raises(llm.LLMError):
        call(backend)


def test_cli_missing_binary(tmp_path):
    backend = llm.ClaudeCliBackend(cli_path=str(tmp_path / "no-such-claude"))
    with pytest.raises(llm.LLMError, match="找不到"):
        call(backend)


def test_cli_timeout(fake_cli, monkeypatch):
    backend, _ = fake_cli
    backend.timeout_seconds = 0.5
    monkeypatch.setenv("FAKE_CLAUDE_SLEEP", "3")
    with pytest.raises(llm.LLMError, match="秒未回應"):
        call(backend)


def test_backend_from_config_and_env(monkeypatch):
    monkeypatch.delenv("STOCKCOUNCIL_LLM_BACKEND", raising=False)
    monkeypatch.setitem(CONFIG, "llm", {"backend": "claude_cli", "cli_model": "haiku"})
    b = llm.get_backend()
    assert isinstance(b, llm.ClaudeCliBackend) and b.cli_model == "haiku"

    llm.set_backend(None)
    monkeypatch.setenv("STOCKCOUNCIL_LLM_BACKEND", "api")
    assert isinstance(llm.get_backend(), llm.ApiBackend)

    llm.set_backend(None)
    monkeypatch.setenv("STOCKCOUNCIL_LLM_BACKEND", "gpt")
    with pytest.raises(llm.LLMError, match="未知"):
        llm.get_backend()


def test_default_backend_is_cli(monkeypatch):
    monkeypatch.delenv("STOCKCOUNCIL_LLM_BACKEND", raising=False)
    monkeypatch.delitem(CONFIG, "llm", raising=False)
    assert isinstance(llm.get_backend(), llm.ClaudeCliBackend)


def test_api_backend_without_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)  # 模擬沒裝 anthropic
    with pytest.raises(llm.LLMError, match="anthropic"):
        call(llm.ApiBackend())


def test_run_agent_saves_report_without_anthropic(fake_cli, temp_db):
    """驗收：不需 API 金鑰、不需 anthropic 套件，Agent 也能產出並存下報告"""
    import sqlite3

    from stock_agents.agents import technical

    backend, read_log = fake_cli
    llm.set_backend(backend)
    package = {
        "stock_id": "2330",
        "snapshot": {"close": 105},
        "recent_indicators": [],
        "chips_10d_net": {},
        "revenue_6m": [],
    }
    report = technical.analyze(package)
    assert report.summary == "站上月線，偏多"
    assert "2330" in read_log()["stdin"]

    conn = sqlite3.connect(temp_db)
    row = conn.execute("SELECT agent, model, report_json FROM agent_reports").fetchone()
    conn.close()
    assert row[0] == "technical_analyst"
    assert row[1].startswith("claude_cli:")
    assert json.loads(row[2])["trend"] == "bullish"
    assert "anthropic" not in sys.modules


def test_require_credentials_follows_backend(monkeypatch):
    import main

    monkeypatch.delenv("STOCKCOUNCIL_LLM_BACKEND", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)

    # claude_cli：找得到執行檔就通過，不需要 API 金鑰
    monkeypatch.setitem(CONFIG, "llm", {"backend": "claude_cli", "cli_path": FAKE_CLI})
    main._require_credentials()

    monkeypatch.setitem(CONFIG, "llm", {"backend": "claude_cli", "cli_path": "/no/such/claude"})
    with pytest.raises(SystemExit):
        main._require_credentials()

    # api：沒有金鑰要擋下
    monkeypatch.setitem(CONFIG, "llm", {"backend": "api"})
    with pytest.raises(SystemExit):
        main._require_credentials()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    main._require_credentials()
