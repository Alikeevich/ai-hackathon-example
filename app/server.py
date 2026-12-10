import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.tutor import Tutor, finalize

app = FastAPI(title="AI Tutor")
tutor = Tutor()


class TutorRequest(BaseModel):
    id: str | int | None = None
    subject: str
    language: str
    task: str
    correct_answer: str
    student_answer: str


DEMO = (Path(__file__).parent / "demo.html").read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def demo():
    return DEMO


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tutor")
def answer(req: TutorRequest):
    row = req.model_dump()
    try:
        parsed, _ = tutor.answer(row)
    except Exception:
        logging.exception("tutor failed")
        parsed = finalize(None, row)
    return parsed.to_dict()
