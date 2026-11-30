"""Tests for answer parsing/formatting. Run: python -m pytest src/test_common.py"""
from fractions import Fraction
import csv, os
from common import parse_number, format_answer, extract_answer, run_code, extract_code, canonical

DATA = os.environ.get("HW4_DATA", os.path.join(os.path.dirname(__file__), "..", "..", "data"))


def test_train_roundtrip():
    with open(os.path.join(DATA, "train.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    bad = [(r["statement"], r["answer"]) for r in rows
           if format_answer(parse_number(r["answer"]), r["statement"]) != r["answer"]]
    assert not bad, bad[:10]


def test_model_formats():
    assert canonical("1 220") == "1220"
    assert canonical("17,70", "5,4 + 12,3") == "17.7"
    assert canonical("0,5", "Обчисли: 926 : 1000") == "1/2"
    assert canonical("18/20") == "9/10"
    assert canonical("2 1/2") == "5/2"
    assert canonical("9.0", "5,4 + 3,6") == "9"


def test_extract_answer():
    assert extract_answer("Крок 1: 5+5=10\nВідповідь: 1 111") == Fraction(1111)
    assert extract_answer("**Відповідь:** 3,08 см") == Fraction("3.08")
    assert extract_answer("отже 42") == 42


def test_run_code():
    txt = "План...\n```python\nanswer = Fraction('5.4') + Fraction('3.6')\n```"
    assert run_code(extract_code(txt)) == 9
    assert run_code("print(0.1 + 0.2)") == Fraction("0.3")
    assert run_code("while True: pass", timeout=1) is None
    assert run_code("answer = 1/0") is None


def test_extract_code_skips_output_block():
    txt = "```python\nanswer = Fraction('27.53') - Fraction('16.8')\nprint(answer)\n```\n## Вивід\n```\n10.71\n```"
    assert run_code(extract_code(txt)) == Fraction("10.73")
    assert run_code("answer = Fraction(27.53) - Fraction(16.8)") == Fraction("10.73")


def test_reimported_fraction_stays_exact():
    assert run_code("from fractions import Fraction\nanswer = Fraction(988.3) * 1000") == 988300
