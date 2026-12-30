"""每日報告的白話理由：一天一次 LLM 呼叫，失敗或寫錯就退回程式模板（計畫 §4.2）

- 送進 LLM 的欄位採白名單（WHITELIST）：只有寫理由需要的訊號數字與規則說明，
  不含股數、成本、帳號或任何持股資料
- LLM 只負責把已觸發的規則改寫成白話；價位、方向、要不要買賣都由程式固定呈現，
  所以送進去的資料不含任何價位（收盤、買賣區間、停損都不給）
- 以下任一情況，該檔理由改用模板句（dots 在 #19 的複查）：
  LLM 失敗或逾時、沒寫到這檔、太長、用了保證性字眼、
  寫出規則文字裡沒有的數字（可能是自己編的價位）、方向和程式判斷相反、
  中性卻寫出看多或看空、寫了操作或價位字眼（買進、賣出、停損、目標價、元⋯）
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel, Field

from stock_agents.config import CONFIG

# 送進 LLM 的欄位（白名單）；新增欄位前先確認不含個人或持股資料
WHITELIST = ("stock_id", "name", "stance", "score", "rules", "no_buy_reasons")

MAX_LEN = 60
BANNED = ("一定", "保證", "穩賺", "必漲", "必跌", "必定", "絕對", "包賺", "沒有風險", "零風險", "無風險", "百分之百", "100%")
BULL_WORDS = ("偏多", "看多", "看漲", "上漲機會大")
BEAR_WORDS = ("偏空", "看空", "看跌", "下跌機會大")
NUM_RE = re.compile(r"\d+(?:\.\d+)?")
# 操作與價位由程式顯示；理由裡出現就退回模板
ACTION_WORDS = ("買進", "買入", "賣出", "賣掉", "可以買", "可以賣", "進場", "出場", "停損", "停利", "目標價",
                "目標", "價位", "加碼", "減碼", "布局", "佈局", "元")
STRONG_WORDS = BULL_WORDS + BEAR_WORDS

SYSTEM = """你是台股新手的助理。使用者會給你一份 JSON，每一筆是一檔股票今天由程式算好的訊號。
請為每一檔寫一句白話理由（繁體中文，40 字以內），說明「為什麼是這個狀態」。
規則：
1. 只能改寫 rules 與 no_buy_reasons 裡的內容，不要加入新的消息或數字。
2. 不要寫任何價位、金額或百分比，也不要寫買進、賣出、停損、目標價、加碼、減碼等操作建議；
   價位和操作提示由程式另外顯示。
3. 不要改變 stance（偏多／中性／偏空），也不要暗示相反方向；中性就不要寫看多或看空。
4. 不要用保證性的字眼，例如「一定」「保證」「穩賺」「必漲」。
5. 用新手聽得懂的話，例如「站上月線」可以說成「股價在近一個月的平均成本之上」。
每一檔都要回覆，stock_id 照抄。"""


class StockReason(BaseModel):
    stock_id: str
    reason: str = Field(description="一句白話理由，40 字以內")


class ReasonBatch(BaseModel):
    reasons: list[StockReason]


@dataclass
class Explanations:
    texts: dict = field(default_factory=dict)       # stock_id -> 理由
    sources: dict = field(default_factory=dict)     # stock_id -> "llm" / "template"
    note: Optional[str] = None                      # 整體退回模板的原因（顯示在報告提醒）

    @property
    def template_count(self) -> int:
        return sum(1 for s in self.sources.values() if s == "template")


# ---------------------------------------------------------------- 輸入

def llm_item(sig, name: str = "") -> dict:
    item = {
        "stock_id": sig.stock_id,
        "name": name,
        "stance": sig.stance_label,
        "score": sig.score,
        "rules": [r.reason for r in sig.rules if r.points != 0],
        "no_buy_reasons": list(sig.no_buy_reasons),
    }
    assert tuple(item) == WHITELIST
    return item


def llm_input(signals: list, names: Optional[dict] = None) -> str:
    names = names or {}
    return json.dumps([llm_item(s, names.get(s.stock_id, "")) for s in signals], ensure_ascii=False)


# ---------------------------------------------------------------- 模板與檢查

def template_reason(sig) -> str:
    if sig.stance == "insufficient":
        return sig.notes[0] if sig.notes else "歷史資料不足，暫不判斷"
    if sig.stance == "bullish":
        picks = [r.reason for r in sig.rules if r.points > 0][:2]
    elif sig.stance == "bearish":
        picks = [r.reason for r in sig.rules if r.points < 0][:2]
    else:
        pos = [r.reason for r in sig.rules if r.points > 0][:1]
        neg = [r.reason for r in sig.rules if r.points < 0][:1]
        picks = pos + neg
    return "，".join(picks) if picks else f"綜合分數 {sig.score:+d}，訊號不明確"


def check_reason(sig, text: str, name: str = "") -> Optional[str]:
    """合格回傳 None，否則回傳不合格原因"""
    t = (text or "").strip()
    if not t:
        return "空白"
    if len(t) > MAX_LEN:
        return "太長"
    for w in BANNED:
        if w in t:
            return f"用了保證性字眼「{w}」"
    if sig.stance == "bullish" and any(w in t for w in BEAR_WORDS):
        return "方向和程式判斷相反"
    if sig.stance == "bearish" and any(w in t for w in BULL_WORDS):
        return "方向和程式判斷相反"
    if sig.stance not in ("bullish", "bearish") and any(w in t for w in STRONG_WORDS):
        return "方向和程式判斷相反（中性不能寫看多或看空）"
    # 數字只能來自規則文字（例如「20 日均線」），不能來自價位；送進去的資料本來就沒有價位
    item = llm_item(sig, name)
    allowed = {float(x) for x in NUM_RE.findall(json.dumps(item["rules"] + item["no_buy_reasons"], ensure_ascii=False))}
    for x in NUM_RE.findall(t):
        if float(x) not in allowed:
            return f"出現規則裡沒有的數字 {x}"
    for w in ACTION_WORDS:
        if w in t:
            return f"寫了操作或價位字眼「{w}」"
    return None


# ---------------------------------------------------------------- 主函式

def explain(signals: list, names: Optional[dict] = None, use_llm: bool = True) -> Explanations:
    names = names or {}
    out = Explanations()
    for s in signals:
        out.texts[s.stock_id] = template_reason(s)
        out.sources[s.stock_id] = "template"
    if not signals:
        return out
    if not use_llm:
        out.note = "白話理由用程式模板（這次沒有呼叫 AI）"
        return out

    from stock_agents import llm

    model = (CONFIG.get("models") or {}).get("analyst", "claude-sonnet-5")
    try:
        batch = llm.parse(model=model, system=SYSTEM, user_content=llm_input(signals, names),
                          schema=ReasonBatch, max_tokens=4096)
    except Exception as e:  # LLMError、逾時、格式不符都退回模板
        out.note = f"AI 說明這次沒有成功（{type(e).__name__}），理由改用程式模板"
        return out

    got = {r.stock_id: r.reason for r in batch.reasons}
    rejected = 0
    for s in signals:
        text = got.get(s.stock_id)
        if text is None or check_reason(s, text, names.get(s.stock_id, "")) is not None:
            rejected += 1
            continue
        out.texts[s.stock_id] = text.strip()
        out.sources[s.stock_id] = "llm"
    if rejected:
        out.note = f"有 {rejected} 檔的 AI 說明沒通過檢查（缺漏、數字或用語不符），改用程式模板"
    return out
