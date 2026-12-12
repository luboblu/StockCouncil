"""LLM 後端：結構化輸出的單一入口，可在本機 Claude Code CLI 與 Anthropic API 之間切換

- claude_cli（預設）：呼叫本機 `claude -p`，用你登入的 Claude 訂閱（Pro/Max）額度，
  不需要 ANTHROPIC_API_KEY。為了確保走訂閱、不誤用 API 金鑰，子程序環境會拿掉
  ANTHROPIC_API_KEY。執行時在空的暫存資料夾、不開任何工具、不載入 MCP、不存 session。
- api：用 anthropic SDK 的 messages.parse，需要 ANTHROPIC_API_KEY（按用量計費）。

設定（config.yaml）：
  llm:
    backend: claude_cli      # 或 api
    cli_path: claude         # claude 執行檔
    cli_model: null          # 例如 sonnet；null 表示沿用各 Agent 設定的模型
    timeout_seconds: 180
環境變數 STOCKCOUNCIL_LLM_BACKEND 可暫時覆蓋 backend。

呼叫失敗一律丟 LLMError，由呼叫端決定要不要退回模板句（例如每日報告的說明文字）。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from typing import Protocol, Type, TypeVar

from pydantic import BaseModel, ValidationError

from stock_agents.config import CONFIG

T = TypeVar("T", bound=BaseModel)

DEFAULTS = {
    "backend": "claude_cli",
    "cli_path": "claude",
    "cli_model": None,
    "timeout_seconds": 180,
}


class LLMError(RuntimeError):
    """LLM 呼叫失敗（找不到 CLI、逾時、回傳錯誤或格式不符）"""


class Backend(Protocol):
    name: str

    def effective_model(self, model: str) -> str: ...

    def parse(self, *, model: str, system: str, user_content: str, schema: Type[T], max_tokens: int) -> T: ...


def llm_config() -> dict:
    cfg = dict(DEFAULTS)
    cfg.update(CONFIG.get("llm") or {})
    env_backend = os.getenv("STOCKCOUNCIL_LLM_BACKEND")
    if env_backend:
        cfg["backend"] = env_backend
    return cfg


class ClaudeCliBackend:
    name = "claude_cli"

    def __init__(self, cli_path: str = "claude", cli_model: str | None = None, timeout_seconds: float = 180):
        self.cli_path = cli_path
        self.cli_model = cli_model
        self.timeout_seconds = timeout_seconds

    def effective_model(self, model: str) -> str:
        return self.cli_model or model

    def build_command(self, *, model: str, system: str, schema: Type[BaseModel]) -> list[str]:
        exe = shutil.which(self.cli_path) or self.cli_path
        cmd = [
            exe, "-p",
            "--output-format", "json",
            "--json-schema", json.dumps(schema.model_json_schema(), ensure_ascii=False),
            "--system-prompt", system,
            "--tools", "",
            "--strict-mcp-config",
            "--no-session-persistence",
        ]
        chosen = self.effective_model(model)
        if chosen:
            cmd += ["--model", chosen]
        return cmd

    @staticmethod
    def child_env() -> dict:
        env = dict(os.environ)
        # 有 API 金鑰時 CLI 會改用金鑰計費；拿掉以確保走訂閱登入
        env.pop("ANTHROPIC_API_KEY", None)
        return env

    def parse(self, *, model: str, system: str, user_content: str, schema: Type[T], max_tokens: int = 4096) -> T:
        cmd = self.build_command(model=model, system=system, schema=schema)
        with tempfile.TemporaryDirectory(prefix="stockcouncil-llm-") as workdir:
            try:
                proc = subprocess.run(
                    cmd,
                    input=user_content,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    cwd=workdir,
                    env=self.child_env(),
                    timeout=self.timeout_seconds,
                )
            except FileNotFoundError as e:
                raise LLMError(f"找不到 Claude Code CLI（{self.cli_path}），請先安裝並登入：claude") from e
            except subprocess.TimeoutExpired as e:
                raise LLMError(f"Claude Code CLI 超過 {self.timeout_seconds} 秒未回應") from e

        if proc.returncode != 0 and not proc.stdout.strip():
            raise LLMError(f"Claude Code CLI 結束碼 {proc.returncode}：{proc.stderr.strip()[:300]}")
        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            raise LLMError(f"Claude Code CLI 輸出不是 JSON：{proc.stdout[:200]!r}") from e
        if payload.get("is_error") or payload.get("subtype", "success") != "success":
            raise LLMError(f"Claude Code CLI 回報錯誤：{str(payload.get('result') or payload.get('subtype'))[:300]}")

        data = payload.get("structured_output")
        if data is None:
            raise LLMError("Claude Code CLI 沒有回傳 structured_output（版本可能太舊，需支援 --json-schema）")
        try:
            return schema.model_validate(data)
        except ValidationError as e:
            raise LLMError(f"LLM 輸出不符合 {schema.__name__} 格式：{e}") from e


class ApiBackend:
    name = "api"

    def __init__(self):
        self._client = None

    def effective_model(self, model: str) -> str:
        return model

    def client(self):
        if self._client is None:
            try:
                import anthropic  # 延遲 import：走 CLI 時不需要安裝或設定金鑰
            except ImportError as e:
                raise LLMError("backend=api 需要 anthropic 套件：pip install anthropic") from e
            self._client = anthropic.Anthropic()
        return self._client

    def parse(self, *, model: str, system: str, user_content: str, schema: Type[T], max_tokens: int = 4096) -> T:
        try:
            response = self.client().messages.parse(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user_content}],
                output_format=schema,
            )
        except LLMError:
            raise
        except Exception as e:  # SDK 的各種錯誤統一包起來
            raise LLMError(f"Anthropic API 呼叫失敗：{e}") from e
        parsed = response.parsed_output
        if parsed is None:
            raise LLMError("Anthropic API 沒有回傳可解析的結構化輸出")
        return parsed


_backend: Backend | None = None


def get_backend() -> Backend:
    global _backend
    if _backend is None:
        cfg = llm_config()
        kind = cfg["backend"]
        if kind == "claude_cli":
            _backend = ClaudeCliBackend(
                cli_path=cfg["cli_path"],
                cli_model=cfg["cli_model"],
                timeout_seconds=float(cfg["timeout_seconds"]),
            )
        elif kind == "api":
            _backend = ApiBackend()
        else:
            raise LLMError(f"未知的 llm.backend：{kind}（可用 claude_cli / api）")
    return _backend


def set_backend(backend: Backend | None) -> None:
    """換掉目前的後端（測試用；傳 None 會在下次呼叫時依設定重建）"""
    global _backend
    _backend = backend


def parse(*, model: str, system: str, user_content: str, schema: Type[T], max_tokens: int = 4096) -> T:
    return get_backend().parse(model=model, system=system, user_content=user_content, schema=schema, max_tokens=max_tokens)
