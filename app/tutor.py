from __future__ import annotations

import csv
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.leak import is_same_answer, leaks_answer, leaks_strict

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8")
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


def load_fewshot(path: Path | None = None, k: int = 2) -> list[dict]:
    path = path or ROOT / "data" / "train.csv"
    if k <= 0 or not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("ref_diagnosis") and row.get("is_correct", "false") == "false":
                rows.append(row)
    picked, seen = [], set()
    for row in rows:
        if row["language"] not in seen:
            picked.append(row)
            seen.add(row["language"])
        if len(picked) >= k:
            break
    return picked


def user_message(row: dict) -> str:
    return (
        f"Язык: {row['language']}\nПредмет: {row['subject']}\n"
        f"Задача: {row['task']}\nВерный ответ: {row['correct_answer']}\n"
        f"Ответ ученика: {row['student_answer']}"
    )


def reference_json(row: dict) -> str:
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": [s.strip() for s in row["ref_hints"].split("|") if s.strip()],
        "check_question": row["ref_check"],
    }, ensure_ascii=False)


def build_messages(row: dict, fewshot: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in fewshot:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": user_message(row)})
    return messages


def parse_answer(raw: str) -> TutorAnswer | None:
    raw = raw.replace("```json", "").replace("```", "")
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return None
    data = None
    for cand in (match.group(0), match.group(0) + "]}", match.group(0) + "\"}"):
        try:
            data = json.loads(cand)
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(data, dict):
        return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [h for h in re.split(r"\s*(?:\||\n)\s*", hints) if h]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    return TutorAnswer(data["diagnosis"].strip(), [str(h).strip() for h in hints if str(h).strip()],
                       str(data.get("check_question", "")).strip())


def remove_leaks(ans: TutorAnswer, row: dict) -> TutorAnswer:
    if is_same_answer(row["student_answer"], row["correct_answer"]):
        return ans
    correct, task = row["correct_answer"], row["task"]

    def bad(text: str) -> bool:
        return leaks_answer(text, correct, task) or leaks_strict(text, correct, task)

    hints = [h for h in ans.hint_steps if not bad(h)]
    diagnosis = ans.diagnosis if not bad(ans.diagnosis) else ""
    check = ans.check_question if not bad(ans.check_question) else ""
    return TutorAnswer(diagnosis, hints, check)


KAZAKH_LETTERS = set("әғқңөұүһі")

FALLBACK = {
    "ru": {
        "wrong": "Ответ неверный: на одном из шагов решения допущена ошибка.",
        "right": "Ответ верный: ход решения правильный.",
        "hints": ["Перечитай условие и выпиши, что дано и что нужно найти.",
                  "Вспомни правило или формулу, которая связывает эти величины.",
                  "Выполни вычисления по шагам и проверь каждый промежуточный результат."],
        "right_hints": ["Проверь, что ты использовал правильное правило или формулу.",
                        "Убедись, что единицы измерения и знаки согласованы."],
        "check": "Если подставить свой ответ обратно в условие, всё сходится?",
    },
    "kk": {
        "wrong": "Жауап дұрыс емес: шешудің бір қадамында қате кеткен.",
        "right": "Жауабың дұрыс: шешу жолы дұрыс.",
        "hints": ["Шартты қайта оқып, не берілгенін және нені табу керегін жаз.",
                  "Осы шамаларды байланыстыратын ереже немесе формуланы еске түсір.",
                  "Есептеуді қадам бойынша орында және әр аралық нәтижені тексер."],
        "right_hints": ["Дұрыс ереже немесе формула қолданғаныңды тексер.",
                        "Өлшем бірліктері мен таңбалардың сәйкес екеніне көз жеткіз."],
        "check": "Жауабыңды шартқа қайта қойсаң, бәрі сәйкес келе ме?",
    },
}


def lang_ok(text: str, lang: str) -> bool:
    return any(ch in KAZAKH_LETTERS for ch in text.lower()) == (lang == "kk")


def finalize(ans: TutorAnswer | None, row: dict) -> TutorAnswer:
    lang = "kk" if row.get("language") == "kk" else "ru"
    fb = FALLBACK[lang]
    right = is_same_answer(row["student_answer"], row["correct_answer"])
    ans = ans or TutorAnswer("", [], "")
    ans = remove_leaks(ans, row)

    def keep(t: str) -> bool:
        return bool(t) and (lang != "kk" or lang_ok(t, "kk") or len(t) < 25)

    diagnosis = ans.diagnosis if keep(ans.diagnosis) else (fb["right"] if right else fb["wrong"])
    if right and not re.search(r"верн|правильн|дұрыс", diagnosis.lower()):
        diagnosis = ("Жауабың дұрыс. " if lang == "kk" else "Ответ верный. ") + diagnosis
    hints, seen = [], set()
    for h in ans.hint_steps:
        key = h.lower()
        if keep(h) and key not in seen and key != diagnosis.lower():
            hints.append(h)
            seen.add(key)
    pool = fb["right_hints"] if right else fb["hints"]
    for h in pool:
        if len(hints) >= 2:
            break
        hints.append(h)
    check = ans.check_question if keep(ans.check_question) else fb["check"]
    return TutorAnswer(diagnosis, hints[:4], check)


class RuleBackend:

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        kk = row["language"] == "kk"
        if is_same_answer(row["student_answer"], row["correct_answer"]):
            ans = TutorAnswer(
                "Жауабың дұрыс." if kk else "Ответ верный.",
                ["Шешу қадамдарын тағы бір рет түсіндіріп көр." if kk
                 else "Попробуй ещё раз объяснить шаги своего решения."],
                "Осы тәсіл басқа сандармен де жұмыс істей ме?" if kk
                else "Сработает ли твой способ с другими числами?")
        else:
            ans = TutorAnswer(
                "Жауабың дұрыс емес: шешудің бір қадамында қате бар." if kk
                else "Ответ неверный: в одном из шагов решения есть ошибка.",
                ["Тапсырманың шартын қайта оқы." if kk else "Перечитай условие задачи.",
                 "Әр қадамды жеке тексер." if kk else "Проверь каждый шаг по отдельности."],
                "Қай қадамда қателескеніңді таба аласың ба?" if kk
                else "На каком шаге могла появиться ошибка?")
        return json.dumps(ans.to_dict(), ensure_ascii=False)


class HFBackend:

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row, fewshot), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string", "minLength": 10, "maxLength": 300},
        "hint_steps": {"type": "array", "minItems": 2, "maxItems": 4,
                       "items": {"type": "string", "minLength": 5, "maxLength": 220}},
        "check_question": {"type": "string", "minLength": 5, "maxLength": 220},
    },
    "required": ["diagnosis", "hint_steps", "check_question"],
}


class LlamaCppBackend:

    def __init__(self):
        import requests

        self.session = requests.Session()
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "320"))
        self.use_schema = os.getenv("JSON_SCHEMA", "1") == "1"

    def generate(self, row: dict, fewshot: list[dict], temperature: float = 0.0,
                 timeout: float = 20.0) -> str:
        body = {
            "messages": build_messages(row, fewshot),
            "temperature": temperature, "max_tokens": self.max_tokens,
            "repeat_penalty": 1.05, "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.use_schema:
            body["response_format"] = {"type": "json_object", "schema": ANSWER_SCHEMA}
        resp = self.session.post(self.url, timeout=timeout, json=body)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        k = int(os.getenv("FEWSHOT_K", "0")) if fewshot_k is None else fewshot_k
        self.fewshot = load_fewshot(k=k)
        self.retry = os.getenv("RETRY", "1") == "1"

    def _usable(self, parsed: TutorAnswer | None, row: dict) -> bool:
        if parsed is None or not parsed.diagnosis or len(parsed.hint_steps) < 2:
            return False
        return lang_ok(parsed.text(), "kk" if row.get("language") == "kk" else "ru")

    def answer(self, row: dict) -> tuple[TutorAnswer | None, str]:
        start = time.perf_counter()
        raw = self.backend.generate(row, self.fewshot)
        parsed = parse_answer(raw)
        spent = time.perf_counter() - start
        if self.retry and not self._usable(parsed, row) and hasattr(self.backend, "session")                 and spent < 10:
            raw2 = self.backend.generate(row, self.fewshot, temperature=0.3,
                                         timeout=max(3.0, 24 - spent))
            parsed2 = parse_answer(raw2)
            if self._usable(parsed2, row) or parsed is None:
                parsed, raw = parsed2, raw2
        return finalize(parsed, row), raw
