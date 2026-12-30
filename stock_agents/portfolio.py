"""持股：讀元大（或其他券商）匯出的庫存檔，並管理每檔的警戒價（計畫 §4.3）

匯出檔放在 portfolio/ 資料夾（已在 .gitignore，不會上傳）。支援 CSV（UTF-8 或 Big5）
與 Excel（.xlsx）。元大匯出檔的實際欄位名稱還沒拿到範例，先用「候選欄位名稱」自動比對，
也可以在 config.yaml 的 portfolio.columns 直接指定。

警戒價（停損基準）規則：
- 你在 portfolio.stops 自己設定的價位優先，系統不會改它
- 沒設定時，用「系統第一次把這檔列入持股那天」訊號算出的停損參考，存進資料庫
- 之後只會往上調（portfolio.trailing_stop 為真時，跟著每天新算的停損參考往上移），
  不會因為支撐下移就跟著往下
- 都沒有時顯示「未設定停損」

隱私：股數、成本只在本機顯示。這個模組不做任何網路連線；持股資料不送進 LLM、
不放進 Telegram 推播、在非互動輸出（例如排程寫進日誌）時也不印股數與成本。
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from stock_agents.config import CONFIG, PROJECT_ROOT

DEFAULTS = {
    "folder": "portfolio",
    "file": None,              # 指定檔名；null 表示用資料夾裡最新的檔案
    "columns": {},             # 例如 {stock_id: 股票代號, shares: 庫存股數, cost: 成本均價}
    "stops": {},               # 你自己設定的警戒價，例如 {"2317": 200}
    "trailing_stop": True,     # 系統記錄的警戒價跟著新的停損參考往上移（只升不降）
}

CANDIDATES = {
    "stock_id": ["股票代號", "證券代號", "商品代號", "代號", "股票代碼", "代碼", "stock_id", "symbol"],
    "name": ["股票名稱", "證券名稱", "商品名稱", "名稱", "name"],
    "shares": ["庫存股數", "現股庫存", "庫存數量", "持有股數", "股數", "數量", "庫存", "shares"],
    "cost": ["成本均價", "平均成本", "持有成本均價", "均價", "成本價", "買進均價", "cost"],
}

EXTENSIONS = (".csv", ".xlsx", ".xls")


def portfolio_config() -> dict:
    cfg = dict(DEFAULTS)
    cfg.update(CONFIG.get("portfolio") or {})
    return cfg


@dataclass
class Holding:
    stock_id: str
    shares: int
    cost: Optional[float] = None
    name: str = ""
    cost_incomplete: bool = False     # 合併的列裡有缺成本的：不顯示均價


# ---------------------------------------------------------------- 讀檔

def find_export(cfg: Optional[dict] = None) -> Optional[Path]:
    c = portfolio_config() if cfg is None else cfg
    folder = Path(c["folder"])
    if not folder.is_absolute():
        folder = PROJECT_ROOT / folder
    if c.get("file"):
        p = folder / c["file"]
        return p if p.exists() else None
    if not folder.is_dir():
        return None
    files = [p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS and not p.name.startswith("~$")]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def _read_raw(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, header=None, dtype=str)
    last = None
    for enc in ("utf-8-sig", "cp950", "big5"):
        try:
            return pd.read_csv(path, header=None, dtype=str, encoding=enc)
        except UnicodeDecodeError as e:
            last = e
    raise ValueError(f"讀不出 {path.name} 的文字編碼") from last


def _clean(x) -> str:
    return re.sub(r"\s+", "", str(x)) if x is not None and str(x) != "nan" else ""


def _find_columns(header: list[str], mapping: dict) -> Optional[dict]:
    found = {}
    for key, names in CANDIDATES.items():
        names = [mapping[key]] if mapping.get(key) else names
        for want in names:
            for i, h in enumerate(header):
                if h == _clean(want):
                    found[key] = i
                    break
            if key in found:
                break
    return found if {"stock_id", "shares"} <= set(found) else None


def _number(x) -> Optional[float]:
    s = _clean(x).replace(",", "")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group()) if m else None


def read_export(path: Path, cfg: Optional[dict] = None) -> list[Holding]:
    """讀匯出檔；表頭可以不在第一列（會在前 15 列裡找）。股數為 0 的列略過"""
    return read_export_full(path, cfg)[0]


def read_export_full(path: Path, cfg: Optional[dict] = None) -> tuple[list[Holding], int]:
    """回傳 (持股, 讀不懂的列數)。讀不懂＝有股票代號但股數讀不出來"""
    c = portfolio_config() if cfg is None else cfg
    raw = _read_raw(path)
    cols = None
    header_row = None
    for r in range(min(15, len(raw))):
        header = [_clean(v) for v in raw.iloc[r].tolist()]
        cols = _find_columns(header, c.get("columns") or {})
        if cols:
            header_row = r
            break
    if cols is None:
        raise ValueError(
            f"{path.name} 找不到「股票代號」和「股數」欄位；請在 config.yaml 的 portfolio.columns 指定欄位名稱"
        )
    rows: dict[str, list] = {}
    names: dict[str, str] = {}
    bad = 0
    for _, row in raw.iloc[header_row + 1:].iterrows():
        code = re.match(r"\d{4,6}[A-Z]?", _clean(row.iloc[cols["stock_id"]]))
        shares = _number(row.iloc[cols["shares"]])
        if code and shares is None:
            bad += 1
            continue
        if not code or not shares or shares <= 0:
            continue
        sid = code.group()
        cost = _number(row.iloc[cols["cost"]]) if "cost" in cols else None
        rows.setdefault(sid, []).append((int(shares), cost))
        names.setdefault(sid, _clean(row.iloc[cols["name"]]) if "name" in cols else "")
    out = []
    for sid, rs in rows.items():   # 同一檔分好幾列（例如現股、零股）：股數相加
        total = sum(n for n, _ in rs)
        if all(c is not None for _, c in rs):
            # 成本齊全才算均價：先加總「股數 × 每股成本」，最後才四捨五入，和列的順序無關
            out.append(Holding(sid, total, round(sum(n * c for n, c in rs) / total, 2), names[sid]))
        else:
            out.append(Holding(sid, total, None, names[sid], cost_incomplete=len(rs) > 1 or "cost" in cols))
    return out, bad


def load_holdings(cfg: Optional[dict] = None) -> tuple[list[Holding], Optional[str]]:
    """回傳 (持股, 說明)；沒有匯出檔時回傳空清單與說明"""
    path = find_export(cfg)
    if path is None:
        return [], "沒有找到持股匯出檔（放在 portfolio/ 資料夾），報告不含持股段落"
    try:
        holdings, bad = read_export_full(path, cfg)
    except Exception as e:
        return [], f"持股匯出檔讀取失敗：{e}"
    if bad:
        return holdings, f"持股匯出檔有 {bad} 列讀不懂，這次先不清除舊的警戒價紀錄"
    return holdings, None


def snapshot_complete(holdings_note: Optional[str]) -> bool:
    """這次匯入是不是完整可信的快照（包括確定全部賣光的空庫存）；只有完整才清掉不再持有的警戒價紀錄"""
    return holdings_note is None


# ---------------------------------------------------------------- 警戒價

def _db_path() -> Path:
    from stock_agents.db import database

    return Path(database.DB_PATH)


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path())
    conn.execute("""CREATE TABLE IF NOT EXISTS holding_stops (
        stock_id TEXT PRIMARY KEY, baseline REAL NOT NULL, set_on TEXT NOT NULL, updated_on TEXT NOT NULL)""")
    return conn


@dataclass
class StopInfo:
    price: Optional[float]
    source: str             # user / recorded / none
    since: Optional[str]    # 記錄日（系統記錄的才有）

    @property
    def label(self) -> str:
        if self.price is None:
            return "未設定停損"
        if self.source == "user":
            return f"你設定的警戒價 {self.price:g}"
        return f"警戒價 {self.price:g}（{self.since} 列入持股時記錄，之後只往上調）"


def update_stops(holdings: list[Holding], signals: dict, cfg: Optional[dict] = None) -> dict:
    """依規則更新並回傳每檔持股的 StopInfo；不再持有的股票紀錄會刪除"""
    c = portfolio_config() if cfg is None else cfg
    user = {str(k): float(v) for k, v in (c.get("stops") or {}).items()}
    held = {h.stock_id for h in holdings}
    result = {}
    conn = _conn()
    try:
        rows = {r[0]: (r[1], r[2]) for r in conn.execute("SELECT stock_id, baseline, set_on FROM holding_stops")}
        for sid in set(rows) - held:
            conn.execute("DELETE FROM holding_stops WHERE stock_id=?", (sid,))
        for sid in held:
            if sid in user:
                result[sid] = StopInfo(user[sid], "user", None)
                continue
            sig = signals.get(sid)
            today_stop = getattr(sig, "stop_loss", None)
            day = getattr(sig, "date", None)
            if sid in rows:
                base, set_on = rows[sid]
                if c.get("trailing_stop", True) and today_stop is not None and today_stop > base:
                    base = today_stop
                    conn.execute("UPDATE holding_stops SET baseline=?, updated_on=? WHERE stock_id=?",
                                 (base, day, sid))
                result[sid] = StopInfo(base, "recorded", set_on)
            elif today_stop is not None:
                conn.execute("INSERT INTO holding_stops VALUES (?, ?, ?, ?)", (sid, today_stop, day, day))
                result[sid] = StopInfo(today_stop, "recorded", day)
            else:
                result[sid] = StopInfo(None, "none", None)
        conn.commit()
    finally:
        conn.close()
    return result
