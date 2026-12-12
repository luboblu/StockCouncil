"""新手手冊（D1）：必須回答 C1 的四個問題，且和程式行為一致"""
from pathlib import Path

GUIDE = Path(__file__).resolve().parent.parent / "docs" / "BEGINNER_GUIDE.md"


def test_guide_answers_four_questions():
    text = GUIDE.read_text(encoding="utf-8")
    for heading in ("訊號什麼時候有效", "哪些情況不追價", "停損價保證能用那個價錢賣掉嗎", "「歷史頻率」和「勝率」有什麼不同"):
        assert heading in text
    assert "只對下一個交易日有效" in text
    assert "不保證" in text and "不是勝率" in text
    assert "不會幫你下單" in text


def test_guide_commands_exist():
    import main  # noqa: F401  確認指令仍存在
    src = (Path(__file__).resolve().parent.parent / "main.py").read_text(encoding="utf-8")
    for cmd in ('"report"', '"backtest-signals"', '"fetch"'):
        assert f"add_parser({cmd}" in src
