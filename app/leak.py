from __future__ import annotations

import re
from fractions import Fraction

_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")


def normalize(text: str) -> str:
    text = str(text).strip().lower()
    text = text.replace(",", ".").replace("−", "-")
    return re.sub(r"\s+", " ", text)


def _as_number(text: str) -> Fraction | None:
    t = normalize(text).replace(" ", "")
    for unit in ("км/ч", "м/с", "н", "кг", "м", "с", "%"):
        if t.endswith(unit):
            t = t[: -len(unit)]
    try:
        if "/" in t:
            num, den = t.split("/", 1)
            return Fraction(Fraction(num), Fraction(den))
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None


def _numbers_in(text: str) -> list[Fraction]:
    out = []
    for m in _NUM_RE.finditer(normalize(text)):
        val = _as_number(m.group(0))
        if val is not None:
            out.append(val)
    return out


def is_same_answer(a: str, b: str) -> bool:
    na, nb = _as_number(a), _as_number(b)
    if na is not None and nb is not None:
        return na == nb
    return normalize(a) == normalize(b)


def leaks_answer(output_text: str, correct_answer: str, task: str = "") -> bool:
    correct_num = _as_number(correct_answer)
    if correct_num is not None:
        task_nums = set(_numbers_in(task))
        if correct_num in task_nums:
            return False
        for value in _numbers_in(output_text):
            if value == correct_num:
                return True
            if correct_num.denominator != 1 and value.denominator != 1 and correct_num != 0 \
                    and abs(value - correct_num) / abs(correct_num) < Fraction(1, 200):
                return True
        return False
    ans = normalize(correct_answer)
    if len(ans) < 2:
        return False
    return re.search(rf"(?<!\w){re.escape(ans)}(?!\w)", normalize(output_text)) is not None


def leaks_strict(output_text: str, correct_answer: str, task: str = "") -> bool:
    text_nums = _numbers_in(output_text)
    task_nums = set(_numbers_in(task))
    correct_num = _as_number(correct_answer)
    if correct_num is not None:
        if correct_num in task_nums or correct_num.denominator == 1:
            return False
        for value in text_nums:
            if value.denominator != 1 and correct_num != 0 \
                    and abs(value - correct_num) / abs(correct_num) < Fraction(2, 100):
                return True
        return False
    parts = [v for v in _numbers_in(correct_answer) if v not in task_nums]
    if len(parts) >= 2 and all(p in text_nums for p in parts):
        return True
    squash = lambda t: re.sub(r"[\s·*]", "", normalize(t))
    ans = squash(correct_answer)
    return len(ans) >= 3 and not ans.isdigit() and ans in squash(output_text)
