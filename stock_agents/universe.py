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


@dataclass
class UniverseMember:
    stock_id: str
    group: str
    etf: bool = False


def universe_config() -> dict:
    cfg = {"groups": list(DEFAULT_GROUPS), "max_daily": 15, "membership_file": None}
    cfg.update(CONFIG.get("universe") or {})
    return cfg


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
    """有成分名單檔才算「當時可知」；否則回測結果是探索性"""
    c = universe_config() if cfg is None else cfg
    return bool(c.get("membership_file"))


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
