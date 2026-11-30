"""Shared utilities: answer parsing and canonical formatting, prompt builders,
and sandboxed execution of model-written Python code (tool use).

The model always produces the answer. The code here only extracts the value the
model wrote (or the value printed by the model's own program) and rewrites it in
the canonical submission format.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from fractions import Fraction

# ---------------------------------------------------------------------------
# Answer parsing and canonical formatting
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"-?\d+(?:[   ]\d{3})*(?:[.,]\d+)?(?:\s*/\s*\d+)?")
_DECIMAL_IN_TEXT = re.compile(r"\d,\d")


def parse_number(text: str) -> Fraction | None:
    """Parse one number written by the model: '1 220', '17,7', '9/10', '2 1/3'."""
    if text is None:
        return None
    s = str(text).strip().replace("−", "-").rstrip(".")
    s = s.replace(" ", " ").replace(" ", " ")
    m = re.fullmatch(r"(-?\d+)\s+(\d+)\s*/\s*(\d+)", s)  # mixed number
    if m:
        whole, num, den = map(int, m.groups())
        if den == 0:
            return None
        sign = -1 if whole < 0 else 1
        return Fraction(whole) + sign * Fraction(num, den)
    s = re.sub(r"(?<=\d)[ ](?=\d{3}\b)", "", s).replace(",", ".")
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", s)
    try:
        if m:
            den = Fraction(m.group(2))
            return Fraction(m.group(1)) / den if den else None
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def _is_terminating(x: Fraction) -> bool:
    d = x.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return d == 1


def format_answer(x: Fraction | None, statement: str = "") -> str:
    """Canonical format used by the competition.

    Integers as '1220'. A non-integer is a decimal with a dot when the problem
    itself is written with decimals (e.g. '5,4 + 3,6'); otherwise it is a reduced
    fraction 'a/b'. This mirrors the reference answers in train.csv.
    """
    if x is None:
        return "0"
    if x.denominator == 1:
        return str(x.numerator)
    if _DECIMAL_IN_TEXT.search(statement or "") and _is_terminating(x):
        s = f"{float(x):.12f}".rstrip("0").rstrip(".")
        if Fraction(s) == x:
            return s
    return f"{x.numerator}/{x.denominator}"


def canonical(text: str, statement: str = "") -> str:
    return format_answer(parse_number(text), statement)


_ANSWER_RE = re.compile(r"[Вв]ідповідь\s*[:：]?\s*\**\s*\$?\s*(" + _NUM_RE.pattern + ")")


def extract_answer(text: str) -> Fraction | None:
    """Value after the last 'Відповідь:' marker, else the last number in the text."""
    if not text:
        return None
    hits = _ANSWER_RE.findall(text)
    if hits:
        return parse_number(hits[-1])
    nums = _NUM_RE.findall(text)
    return parse_number(nums[-1]) if nums else None


# ---------------------------------------------------------------------------
# Tool use: run the Python program written by the model
# ---------------------------------------------------------------------------

_RUNNER = r"""
import sys, math, json, fractions
class Fraction(fractions.Fraction):
    # Fraction(27.53) from a float is taken as the decimal the model wrote, not its binary value
    def __new__(cls, numerator=0, denominator=None):
        if isinstance(numerator, float):
            numerator = repr(numerator)
        if isinstance(denominator, float):
            denominator = fractions.Fraction(repr(denominator))
        return fractions.Fraction(numerator, denominator) if denominator is not None else fractions.Fraction(numerator)
import re
src = sys.stdin.read()
# keep our exact Fraction even if the program re-imports the standard one
src = re.sub(r"^\s*from\s+fractions\s+import\s+Fraction\s*$", "", src, flags=re.M)
ns = {"Fraction": Fraction, "math": math, "__name__": "__main__"}
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(src, ns)
val = ns.get("answer", None)
out = buf.getvalue().strip().splitlines()
if val is None and out:
    val = out[-1]
if isinstance(val, float):
    val = repr(round(val, 9))
print(json.dumps(str(val) if val is not None else None))
"""


_BLOCK_RE = re.compile(r"```([A-Za-z]*)[ \t]*\n(.*?)```", re.S)


def extract_code(text: str) -> str | None:
    """Last ```python block; otherwise the last untagged block that looks like code
    (models often add an untagged block with the expected output after the code)."""
    blocks = _BLOCK_RE.findall(text or "")
    tagged = [b for lang, b in blocks if lang.lower() in ("python", "py", "python3")]
    if tagged:
        return tagged[-1]
    code_like = [b for lang, b in blocks if re.search(r"^\s*(answer\s*=|print\(|import |from |def )", b, re.M)]
    return code_like[-1] if code_like else None


def run_code(code: str, timeout: float = 5.0) -> Fraction | None:
    """Execute model-written code in a separate Python process with a timeout."""
    if not code:
        return None
    try:
        res = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER], input=code, capture_output=True,
            text=True, timeout=timeout,
        )
        if res.returncode != 0:
            return None
        val = json.loads(res.stdout.strip().splitlines()[-1])
        if val is None:
            return None
        if re.fullmatch(r"-?\d+\.\d{10,}", val.strip()):  # float noise from print()
            val = repr(round(float(val), 9))
        return parse_number(val)
    except Exception:
        return None


def run_codes(codes: list[str | None], timeout: float = 5.0, workers: int = 8) -> list[Fraction | None]:
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda c: run_code(c, timeout), codes))


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYS_DIRECT = (
    "Ти вчитель математики 5 класу. Дай лише остаточну числову відповідь "
    "у форматі «Відповідь: <число>» без пояснень. Десяткові дроби пиши через кому, "
    "звичайні дроби як a/b."
)

SYS_COT = (
    "Ти уважний вчитель математики 5 класу. Розв'язуй задачу крок за кроком, "
    "записуючи кожну дію й перевіряючи обчислення (особливо додавання, віднімання "
    "стовпчиком і дії з десятковими дробами). Наприкінці напиши окремим рядком "
    "«Відповідь: <число>». Відповідь має бути одним числом без одиниць вимірювання. "
    "Звичайні дроби записуй як a/b."
)

SYS_POT = (
    "Ти вчитель математики 5 класу й програміст. Прочитай задачу, коротко поясни "
    "план розв'язання, а потім напиши програму на Python, яка обчислює відповідь. "
    "Правила програми:\n"
    "- код у блоці ```python ... ```;\n"
    "- використовуй точну арифметику: Fraction('5.4') замість 5.4 для десяткових "
    "дробів і Fraction(a, b) для звичайних;\n"
    "- збережи остаточне число у змінній answer;\n"
    "- відповідь має бути одним числом без одиниць вимірювання.\n"
    "Після блоку коду нічого не пиши: програму виконаємо ми."
)


def user_msg(statement: str) -> str:
    return f"Задача: {statement}"


def fewshot_cot_turns(examples: list[dict]) -> list[dict]:
    """Few-shot demonstrations built only from train.csv fields (statement, steps, answer)."""
    turns = []
    for ex in examples:
        steps = json.loads(ex["steps"]) if ex.get("steps") else []
        body = ""
        if steps:
            body = "Проміжні результати: " + "; ".join(str(s) for s in steps) + ".\n"
        turns.append({"role": "user", "content": user_msg(ex["statement"])})
        turns.append({"role": "assistant", "content": body + f"Відповідь: {ex['answer']}"})
    return turns


def build_messages(strategy: str, statement: str, shots: list[dict] | None = None) -> list[dict]:
    """Gemma has no system role in its chat template, so the instruction is
    prepended to the first user turn."""
    sys_prompt = {"direct": SYS_DIRECT, "cot": SYS_COT, "fewshot": SYS_COT, "pot": SYS_POT}[strategy]
    turns = fewshot_cot_turns(shots) if (strategy == "fewshot" and shots) else []
    turns.append({"role": "user", "content": user_msg(statement)})
    turns[0] = {"role": "user", "content": sys_prompt + "\n\n" + turns[0]["content"]}
    return turns


def majority(values: list[Fraction | None]) -> Fraction | None:
    vals = [v for v in values if v is not None]
    return Counter(vals).most_common(1)[0][0] if vals else None


# ---------------------------------------------------------------------------
# Data split
# ---------------------------------------------------------------------------

def val_split(rows: list[dict], frac: float = 0.2, seed: int = 42) -> set[str]:
    """Fixed validation ids: `frac` of each skill, sampled with a fixed seed."""
    import random
    by_skill: dict[str, list[str]] = {}
    for r in rows:
        by_skill.setdefault(r["skill"], []).append(r["id"])
    rng = random.Random(seed)
    val = set()
    for skill in sorted(by_skill):
        ids = sorted(by_skill[skill])
        val.update(rng.sample(ids, max(1, round(frac * len(ids)))))
    return val
