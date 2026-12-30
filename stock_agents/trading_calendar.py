"""台股交易日曆（dots 在 #14 的審查：「下一個交易日」不能只用平日）

休市日來自證交所的「市場開休市日期」，存成本機檔 data/tw_holidays.json：

    {"source": "...", "fetched_at": "...", "years": {"2026": ["2026-01-01", ...]}}

只有檔案裡「有那一年」才算知道那年的日曆；不知道的年份，函式一律回傳 None，
呼叫端要顯示「有效日未確認」，不能把平日當成交易日。

週六補班日證交所不開盤，所以週末一律當休市。
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional

from stock_agents.config import CONFIG, PROJECT_ROOT

HOLIDAY_FILE = "data/tw_holidays.json"
TWSE_URL = "https://www.twse.com.tw/rwd/zh/holidaySchedule/holidaySchedule?response=json&queryYear={roc}"
# 證交所表上「有開盤」的列（例如農曆春節前最後交易日、開始交易日），不能當休市
TRADING_ROW = re.compile(r"(最後交易|開始交易|開始營業)")
MAX_SCAN_DAYS = 31

_override: Optional[dict[int, set[date]]] = None


def holiday_path() -> Path:
    p = Path((CONFIG.get("calendar") or {}).get("holiday_file") or HOLIDAY_FILE)
    return p if p.is_absolute() else PROJECT_ROOT / p


def set_override(years: Optional[dict[int, Iterable]]) -> None:
    """測試用：直接指定 {年份: 休市日}；傳 None 改回讀檔"""
    global _override
    if years is None:
        _override = None
    else:
        _override = {int(y): {_to_date(d) for d in ds} for y, ds in years.items()}


def _to_date(d) -> date:
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    return datetime.strptime(str(d)[:10], "%Y-%m-%d").date()


def load_holidays() -> dict[int, set[date]]:
    if _override is not None:
        return _override
    p = holiday_path()
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        years = {int(y): {_to_date(d) for d in ds} for y, ds in (raw.get("years") or {}).items()}
    except (ValueError, OSError, TypeError):
        return {}
    # 既有快取也要核對：存在 2027 底下的日期必須都是 2027 年，否則當作那年沒有日曆
    return {y: ds for y, ds in years.items() if ds and all(d.year == y for d in ds)}


def known_years() -> list[int]:
    return sorted(load_holidays())


def is_trading_day(d) -> Optional[bool]:
    """True/False；那一年沒有日曆時回傳 None"""
    d = _to_date(d)
    if d.weekday() >= 5:
        return False
    hol = load_holidays()
    if d.year not in hol:
        return None
    return d not in hol[d.year]


def next_trading_day(d) -> Optional[date]:
    """d 之後的第一個交易日；碰到沒有日曆的年份回傳 None"""
    cur = _to_date(d)
    for _ in range(MAX_SCAN_DAYS):
        cur += timedelta(days=1)
        t = is_trading_day(cur)
        if t is None:
            return None
        if t:
            return cur
    return None


def trading_days_between(start, end) -> Optional[int]:
    """(start, end] 之間有幾個交易日；日曆不完整回傳 None"""
    a, b = _to_date(start), _to_date(end)
    if b <= a:
        return 0
    n = 0
    cur = a
    while cur < b:
        cur += timedelta(days=1)
        t = is_trading_day(cur)
        if t is None:
            return None
        n += int(t)
    return n


def weekdays_between(start, end) -> int:
    """(start, end] 之間的平日數；只在沒有日曆時當作近似值，顯示時要寫「平日」"""
    a, b = _to_date(start), _to_date(end)
    n, cur = 0, a
    while cur < b:
        cur += timedelta(days=1)
        n += int(cur.weekday() < 5)
    return n


def stale_text(start, end) -> tuple[int, str]:
    """資料落後多久，回傳 (天數, 說明文字的單位)"""
    n = trading_days_between(start, end)
    if n is None:
        return weekdays_between(start, end), "個平日（休市日曆未確認）"
    return n, "個交易日"


# ---------------------------------------------------------------- 下載

def parse_twse(payload: dict) -> set[date]:
    """解析證交所 holidaySchedule 的 JSON，回傳休市日

    欄位格式還沒用真實回傳核對過（這個環境連不到證交所），
    日期同時接受西元 2026-01-01 與民國 115/01/01。
    """
    rows = payload.get("data") or []
    out: set[date] = set()
    for row in rows:
        if not row:
            continue
        text = " ".join(str(x) for x in row[1:])
        if TRADING_ROW.search(text):
            continue
        d = _parse_any_date(str(row[0]))
        if d is not None and d.weekday() < 5:
            out.add(d)
    return out


def _parse_any_date(s: str) -> Optional[date]:
    s = s.strip()
    m = re.match(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})", s)
    if m:
        return date(int(m[1]), int(m[2]), int(m[3]))
    m = re.match(r"^(\d{2,3})[-/](\d{1,2})[-/](\d{1,2})", s)
    if m:
        return date(int(m[1]) + 1911, int(m[2]), int(m[3]))
    return None


def save_year(year: int, holidays: Iterable, source: str = "TWSE") -> Path:
    p = holiday_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = {}
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            raw = {}
    years = raw.get("years") or {}
    years[str(year)] = sorted(str(_to_date(d)) for d in holidays)
    raw.update({"source": source, "fetched_at": datetime.now().isoformat(timespec="seconds"), "years": years})
    p.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def check_year(payload: dict, holidays: set, year: int) -> None:
    """證交所回傳的年份要和查詢的一致（dots：查 115 年可能拿到 116 年的表）"""
    q = str(payload.get("queryYear") or "").strip()
    if q:
        m = re.search(r"\d+", q)
        got = int(m.group()) if m else None
        if got is not None and got < 1000:
            got += 1911
        if got != year:
            raise ValueError(f"查 {year} 年，證交所回傳的是 {q} 年的表")
    wrong = sorted(d for d in holidays if d.year != year)
    if wrong:
        raise ValueError(f"查 {year} 年，回傳裡有 {wrong[0]} 等其他年份的日期")


def fetch_year(year: int, timeout: int = 15) -> set[date]:
    import requests

    r = requests.get(TWSE_URL.format(roc=year - 1911), timeout=timeout)
    r.raise_for_status()
    payload = r.json()
    if str(payload.get("stat", "ok")).lower() not in ("ok", ""):
        raise ValueError(f"證交所回傳 {payload.get('stat')}")
    hol = parse_twse(payload)
    if not hol:
        raise ValueError("證交所回傳沒有休市日，格式可能變了")
    check_year(payload, hol, year)
    return hol


def ensure_years(years: Iterable[int]) -> list[str]:
    """沒有日曆的年份試著下載；回傳要提醒使用者的訊息"""
    msgs = []
    have = set(known_years())
    for y in sorted(set(years) - have):
        try:
            save_year(y, fetch_year(y))
            msgs.append(f"已下載 {y} 年台股休市日")
        except Exception as e:  # 網路不通或格式變了：報告照出，有效日標「未確認」
            msgs.append(f"沒有取得 {y} 年台股休市日（{e}），訊號有效日會標「未確認」")
    return msgs


def years_needed(today=None) -> list[int]:
    """報告要用的年份：今年，12 月再加明年（跨年那幾天才算得出下一個交易日）"""
    today = _to_date(today) if today is not None else date.today()
    return [today.year] + ([today.year + 1] if today.month == 12 else [])


def prepare(today=None) -> list[str]:
    """CLI 和網頁共用：產報告前先準備好需要的年份"""
    return ensure_years(years_needed(today))
