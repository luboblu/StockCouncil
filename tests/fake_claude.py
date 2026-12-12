#!/usr/bin/env python3
"""假的 claude CLI：記錄收到的參數、環境與輸入，並依環境變數回傳指定內容

FAKE_CLAUDE_LOG       記錄檔路徑（JSON）
FAKE_CLAUDE_STDOUT    要印出的內容（原樣）
FAKE_CLAUDE_EXIT      結束碼（預設 0）
FAKE_CLAUDE_SLEEP     先睡幾秒（測逾時）
"""
import json
import os
import sys
import time

log = os.environ.get("FAKE_CLAUDE_LOG")
if log:
    with open(log, "w", encoding="utf-8") as f:
        json.dump({
            "argv": sys.argv[1:],
            "stdin": sys.stdin.read(),
            "cwd": os.getcwd(),
            "has_api_key": "ANTHROPIC_API_KEY" in os.environ,
        }, f, ensure_ascii=False)
time.sleep(float(os.environ.get("FAKE_CLAUDE_SLEEP", "0")))
sys.stdout.write(os.environ.get("FAKE_CLAUDE_STDOUT", ""))
sys.exit(int(os.environ.get("FAKE_CLAUDE_EXIT", "0")))
