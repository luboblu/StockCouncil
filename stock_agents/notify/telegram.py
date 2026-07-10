"""Telegram 推播（未設定 token 則靜默略過）

設定方式：
  1. 跟 @BotFather 建 bot 拿 TELEGRAM_BOT_TOKEN
  2. 跟 bot 說話後，開 https://api.telegram.org/bot<TOKEN>/getUpdates 找 chat id
  3. 寫入 .env：TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID
"""
from __future__ import annotations

import os

import requests


def send(text: str) -> bool:
    """推播訊息；未設定或失敗回 False（不丟例外，不阻斷主流程）"""
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return False
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text},
            timeout=30,
        )
        return resp.ok
    except Exception:
        return False
