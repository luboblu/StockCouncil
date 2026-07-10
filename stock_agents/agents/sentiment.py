"""新聞情緒分析師 Agent（用 Haiku 省成本）"""
from __future__ import annotations

import json

from stock_agents.agents.base import run_agent
from stock_agents.agents.schema import SentimentReport
from stock_agents.config import CONFIG
from stock_agents.data import finmind

SYSTEM_PROMPT = """你是一位台股新聞情緒分析師，隸屬於一個多 Agent 投資決策系統。

你的職責：
- 根據近期新聞標題判斷市場對該股的情緒（利多/利空/中性）
- 區分「實質重大訊息」（財報、訂單、擴產、法說、處分）與「雜訊」（盤勢閒聊、目標價喊話）
- key_events 只放實質重大事件，沒有就給空陣列
- 同一事件被多家媒體報導只算一次
- 新聞很少或都是雜訊時，score 給 0 附近並降低 confidence

注意：你只看新聞情緒，不做技術或基本面判斷。"""


def analyze(stock_id: str, days: int = 14, max_news: int = 60) -> SentimentReport:
    news_df = finmind.fetch_news(stock_id, days=days)
    if news_df.empty:
        titles = []
    else:
        titles = (
            news_df.sort_values("date", ascending=False)
            .head(max_news)[["date", "title"]]
            .to_dict("records")
        )

    user_content = (
        f"請分析股票 {stock_id} 近 {days} 天的新聞情緒。\n\n"
        f"## 新聞標題（共 {len(titles)} 則）\n{json.dumps(titles, ensure_ascii=False)}"
    )
    return run_agent(
        agent_name="sentiment_analyst",
        model=CONFIG["models"]["sentiment"],
        system=SYSTEM_PROMPT,
        user_content=user_content,
        schema=SentimentReport,
        stock_id=stock_id,
    )
