"""股票池與每日挑選規則（計畫 §4.5、issue #15）

回測（B3）與每日報告（C1）共用這一套規則，避免報告引用另一套策略的回測。

股票池
  config.yaml 的 universe.groups 選哪幾組（large_cap / etf / mid_cap / custom），
  再加上 watchlist 與你的持股。

當時可知（point-in-time）
  某一天某檔股票「可以被選」的條件，只用那天（含）以前的資料：
    - 那天有成交資料（還沒上市、已下市、停牌的日子都不算）
    - 若有提供成分名單檔（universe.membership_file），那天必須在名單期間內
  分組清單是「今天」挑的，拿來回推過去會有倖存者偏差：沒有提供成分名單檔時，
  回測結果一律標成「探索性」，不能拿來判定上線（dots 審查第 4 點）。

每日挑選
  1. 持股一律列入（不受檔數限制）
  2. 其餘只挑「有可執行買點」的訊號，依總分高到低、同分比近 20 日均量、再比代號
  3. 取前 max_daily 檔；其他列為「觀望」，只給一行
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from stock_agents.config import CONFIG, PROJECT_ROOT

DEFAULT_GROUPS = ["large_cap", "etf"]
GROUP_LABELS = {
    "large_cap": "大型權值股（自訂示範清單，非官方指數成分）",
    "etf": "大盤型 ETF",
    "mid_cap": "中型股",
    "custom": "自選",
}
SETTINGS_FILE = "data/universe_settings.json"   # 設定介面（C3）存的個人設定，不上傳
MAX_DAILY_RANGE = (1, 50)


@dataclass
class UniverseMember:
    stock_id: str
    group: str
    etf: bool = False


def universe_config() -> dict:
    """config.yaml 的 universe，再套上設定介面存的個人設定（groups、custom、max_daily）"""
    cfg = {"groups": list(DEFAULT_GROUPS), "max_daily": 15, "membership_file": None}
    cfg.update(CONFIG.get("universe") or {})
    user = load_settings()
    for key in ("groups", "custom", "max_daily"):
        if key in user:
            cfg[key] = user[key]
    return cfg


# ---------------------------------------------------------------- 設定介面（C3）

def settings_path() -> Path:
    p = Path((CONFIG.get("universe") or {}).get("settings_file") or SETTINGS_FILE)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_settings() -> dict:
    import json

    p = settings_path()
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # 檔案壞掉就當沒有個人設定
        return {}


def known_groups() -> list[str]:
    base = CONFIG.get("universe") or {}
    found = [g for g in GROUP_LABELS if g in base or g == "custom"]
    return found + [g for g in base if isinstance(base.get(g), list) and g not in found and g != "groups"]


def validate_settings(data: dict) -> dict:
    """檢查並整理設定；不合法丟 ValueError（訊息給新手看）"""
    import re

    out = {}
    if "groups" in data:
        groups = [str(g) for g in data["groups"]]
        unknown = [g for g in groups if g not in known_groups()]
        if unknown:
            raise ValueError(f"不認得的組別：{', '.join(unknown)}；可選 {', '.join(known_groups())}")
        out["groups"] = list(dict.fromkeys(groups))
    if "custom" in data:
        codes = [str(c).strip().upper() for c in data["custom"] if str(c).strip()]
        bad = [c for c in codes if not re.fullmatch(r"\d{4,6}[A-Z]?", c)]
        if bad:
            raise ValueError(f"股票代號格式不對：{', '.join(bad)}（例如 2330、0050、00878）")
        out["custom"] = list(dict.fromkeys(codes))
    if "max_daily" in data:
        n = int(data["max_daily"])
        lo, hi = MAX_DAILY_RANGE
        if not lo <= n <= hi:
            raise ValueError(f"每天最多列出的檔數要在 {lo}～{hi} 之間")
        out["max_daily"] = n
    if "use_llm" in data:
        out["use_llm"] = bool(data["use_llm"])
    return out


def save_settings(changes: dict) -> dict:
    """合併進現有個人設定並存檔，回傳存好的設定"""
    import json

    merged = {**load_settings(), **validate_settings(changes)}
    if merged.get("custom") and "custom" not in merged.get("groups", universe_config()["groups"]):
        merged["groups"] = list(merged.get("groups", universe_config()["groups"])) + ["custom"]
    p = settings_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    return merged


def report_uses_llm() -> bool:
    """每日報告要不要呼叫 AI 寫白話理由（設定介面可關掉）；預設要"""
    return bool(load_settings().get("use_llm", True))


def describe(cfg: Optional[dict] = None) -> str:
    c = universe_config() if cfg is None else cfg
    lines = ["目前的選股範圍："]
    for g in known_groups():
        mark = "☑" if g in (c.get("groups") or []) else "☐"
        codes = c.get(g) or []
        lines.append(f"  {mark} {GROUP_LABELS.get(g, g)}（{g}）：{', '.join(map(str, codes)) or '（空）'}")
    lines.append(f"  每天最多列出 {c['max_daily']} 檔有買點的股票（持股另外列，不算在內）")
    lines.append(f"  每日報告用 AI 寫白話理由：{'是' if report_uses_llm() else '否（用程式模板）'}")
    lines.append(f"  合計 {len(members(cfg=c))} 檔（含 watchlist）")
    return "\n".join(lines)


def members(extra: Iterable[str] = (), cfg: Optional[dict] = None) -> list[UniverseMember]:
    """選定組別 + watchlist + extra（例如持股）的去重清單，保持設定檔順序"""
    c = universe_config() if cfg is None else cfg
    seen: dict[str, UniverseMember] = {}

    def add(sid, group):
        sid = str(sid).strip()
        if sid and sid not in seen:
            seen[sid] = UniverseMember(sid, group, etf=(group == "etf"))

    for g in c.get("groups") or []:
        for sid in c.get(g) or []:
            add(sid, g)
    for sid in CONFIG.get("watchlist") or []:
        add(sid, "watchlist")
    for sid in extra:
        add(sid, "holding")
    return list(seen.values())


def is_etf(stock_id: str, cfg: Optional[dict] = None) -> bool:
    c = universe_config() if cfg is None else cfg
    return str(stock_id) in {str(s) for s in (c.get("etf") or [])}


# ---------------------------------------------------------------- 當時可知

def load_membership(cfg: Optional[dict] = None) -> Optional[pd.DataFrame]:
    """成分名單檔（CSV：stock_id,start,end；end 空白表示至今）；沒設定回傳 None"""
    c = universe_config() if cfg is None else cfg
    path = c.get("membership_file")
    if not path:
        return None
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    df = pd.read_csv(p, dtype={"stock_id": str})
    df["start"] = pd.to_datetime(df["start"])
    df["end"] = pd.to_datetime(df["end"])
    return df


def is_point_in_time(cfg: Optional[dict] = None) -> bool:
    """有設定成分名單檔（只代表有輸入，不代表完整；完整與否看 membership_coverage）"""
    c = universe_config() if cfg is None else cfg
    return bool(c.get("membership_file"))


def members_during(membership: Optional[pd.DataFrame], start, end) -> list[str]:
    """回測期間內曾經在成分名單裡的代號（含後來被剔除的）"""
    if membership is None or membership.empty:
        return []
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    rows = membership[(membership["start"] <= e) & (membership["end"].isna() | (membership["end"] >= s))]
    return list(dict.fromkeys(rows["stock_id"].astype(str)))


def membership_coverage(membership: Optional[pd.DataFrame], prices: dict, start, end,
                        slack_days: int = 10) -> list[str]:
    """歷史股票池能不能算「當時可知」；回傳問題清單，空清單才可以取消探索性

    dots 在 #17 的複查：有檔案不代表名單完整、行情也載入了。
    """
    if membership is None:
        return ["沒有歷史成分名單"]
    if membership.empty:
        return ["成分名單是空的"]
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    active = membership[(membership["start"] <= e) & (membership["end"].isna() | (membership["end"] >= s))]
    if active.empty:
        return ["成分名單在回測期間內沒有任何股票"]
    first = membership["start"].min()
    problems = []
    if first > s + pd.Timedelta(days=slack_days):
        problems.append(f"成分名單從 {first.date()} 才開始，回測從 {s.date()} 開始")
    missing, short = [], []
    for sid, rows in active.groupby(active["stock_id"].astype(str)):
        p = prices.get(sid)
        if p is None or p.empty:
            missing.append(sid)
            continue
        dates = pd.to_datetime(p["date"])
        for _, r in rows.iterrows():
            need_s = max(s, r["start"])
            need_e = min(e, r["end"]) if pd.notna(r["end"]) else e
            if dates.min() > need_s + pd.Timedelta(days=slack_days) or dates.max() < need_e - pd.Timedelta(days=slack_days):
                short.append(sid)
                break
    if missing:
        problems.append(f"名單上的股票缺行情：{', '.join(missing[:10])}{'…' if len(missing) > 10 else ''}")
    if short:
        problems.append(f"名單上的股票行情不完整：{', '.join(short[:10])}{'…' if len(short) > 10 else ''}")
    return problems


def eligible_on(
    stock_id: str,
    date,
    price_df: pd.DataFrame,
    membership: Optional[pd.DataFrame] = None,
) -> tuple[bool, str]:
    """那一天這檔能不能被選；回傳 (能否, 原因)"""
    d = pd.Timestamp(date)
    dates = pd.to_datetime(price_df["date"])
    if not (dates == d).any():
        if dates.empty or d < dates.min():
            return False, "尚未上市或沒有資料"
        if d > dates.max():
            return False, "已下市或資料中斷"
        return False, "當天沒有成交（停牌）"
    if membership is not None:
        rows = membership[membership["stock_id"] == str(stock_id)]
        inside = ((rows["start"] <= d) & (rows["end"].isna() | (rows["end"] >= d))).any()
        if not inside:
            return False, "當天不在成分名單內"
    return True, ""


# ---------------------------------------------------------------- 每日挑選

@dataclass
class DailySelection:
    holdings: list = field(default_factory=list)     # 持股的訊號（全部列出）
    featured: list = field(default_factory=list)     # 有買點、排序後前 N 檔
    others: list = field(default_factory=list)       # 其餘（觀望），一行帶過
    dropped_for_cap: int = 0                         # 有買點但超過上限而沒列進 featured 的檔數


def rank_key(sig) -> tuple:
    vol = sig.avg_volume_lots or 0.0
    return (-sig.score, -vol, sig.stock_id)


def select_daily(signals: list, holdings: Iterable[str] = (), max_daily: Optional[int] = None) -> DailySelection:
    n = universe_config()["max_daily"] if max_daily is None else max_daily
    held = {str(h) for h in holdings}
    out = DailySelection()
    candidates = []
    for sig in signals:
        if sig.stock_id in held:
            out.holdings.append(sig)
        elif sig.has_buy_point:
            candidates.append(sig)
        else:
            out.others.append(sig)
    candidates.sort(key=rank_key)
    out.featured = candidates[:n]
    rest = candidates[n:]
    out.dropped_for_cap = len(rest)
    out.others = sorted(out.others + rest, key=rank_key)
    out.holdings.sort(key=lambda s: s.stock_id)
    return out
