"""風控規則：否決條件與部位公式（記錄目前行為，之後改動要讓這裡跟著改）"""
import pytest

from stock_agents.agents import risk
from stock_agents.agents.schema import TradeDecision
from stock_agents.config import CONFIG


@pytest.fixture(autouse=True)
def fixed_risk_config(monkeypatch):
    """固定測試用資金參數，不受 config.yaml 調整影響"""
    monkeypatch.setitem(CONFIG["risk"], "total_capital", 1_000_000)
    monkeypatch.setitem(CONFIG["risk"], "risk_per_trade", 0.02)
    monkeypatch.setitem(CONFIG["risk"], "max_position_pct", 0.20)


def decision(action="buy", entry=100.0, stop=95.0, tp=110.0, conviction=1.0):
    return TradeDecision(
        action=action, entry_price=entry, stop_loss=stop, take_profit=tp,
        conviction=conviction, reasoning="test",
    )


def test_hold_needs_no_position():
    r = risk.check(decision(action="hold", entry=None, stop=None, tp=None))
    assert r.verdict == "no_action"
    assert r.shares == 0


def test_sell_is_passed_through():
    assert risk.check(decision(action="sell", entry=None, stop=None, tp=None)).verdict == "approved"


@pytest.mark.parametrize(
    "entry, stop, tp, why",
    [
        (None, 95, 110, "缺進場價"),
        (100, None, 110, "缺停損價"),
        (100, 100, 110, "停損不低於進場"),
        (100, 105, 110, "停損高於進場"),
        (100, 80, 150, "停損距離 20% 超過 15%"),
        (100, 95, 106, "風險報酬比 1.2 低於 1.5"),
    ],
)
def test_vetoes(entry, stop, tp, why):
    r = risk.check(decision(entry=entry, stop=stop, tp=tp))
    assert r.verdict == "vetoed", why
    assert r.shares == 0


def test_position_capped_by_max_position_pct():
    # 風險公式 20000/5 = 4000 股；上限 200000/100 = 2000 股 → 取 2000，標記 reduced
    r = risk.check(decision(entry=100, stop=95, tp=110))
    assert r.verdict == "reduced"
    assert r.shares == 2000
    assert r.lots == 2.0
    assert r.position_value == 200_000
    assert r.risk_amount == 10_000


def test_position_by_risk_formula():
    # 風險公式 20000/10 = 2000 股；上限也是 2000 → 不算 reduced
    r = risk.check(decision(entry=100, stop=90, tp=120))
    assert r.verdict == "approved"
    assert r.shares == 2000


def test_conviction_scales_down_and_rounds_to_lots():
    # 2000 × 0.8 = 1600 → 整張向下取整 1000
    assert risk.check(decision(entry=100, stop=95, tp=110, conviction=0.8)).shares == 1000
    # conviction 低於 0.5 也只砍半：2000 × 0.5 = 1000
    assert risk.check(decision(entry=100, stop=95, tp=110, conviction=0.1)).shares == 1000


def test_odd_lot_rounds_to_100_shares():
    # 高價股：上限 200000/1000 = 200 股，不足一張 → 目前以 100 股倍數處理
    # （台股零股其實可以 1 股為單位，見 docs/IMPROVEMENT_PLAN.md 缺口）
    r = risk.check(decision(entry=1000, stop=950, tp=1100))
    assert r.shares == 200
    r = risk.check(decision(entry=1000, stop=950, tp=1100, conviction=0.7))
    assert r.shares == 100  # 140 → 100


def test_too_small_position_is_vetoed(monkeypatch):
    monkeypatch.setitem(CONFIG["risk"], "total_capital", 10_000)
    # 上限 2000/1000 = 2 股 → 不足 100 股 → 否決
    r = risk.check(decision(entry=1000, stop=950, tp=1100))
    assert r.verdict == "vetoed"
