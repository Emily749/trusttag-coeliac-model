"""
Local inference API for the trained model.

    uvicorn serve:app --reload --port 8000

trusttag-coeliac-demo's /api/verdict route calls POST /predict here when
this server is running, and falls back to its own mocked heuristic when
it isn't — see that repo's README for how the two are wired together.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from predict import GlutenModel

app = FastAPI(title="TrustTag Coeliac — trained model server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001"],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)

_model = GlutenModel()

REPORTS_PATH = Path("data/reports.jsonl")


class PredictRequest(BaseModel):
    name: str | None = None
    ingredients: str
    mayContain: str | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(body: PredictRequest):
    return _model.predict(body.ingredients, body.mayContain or "")


class ReportVerdict(BaseModel):
    status: str
    confidence: float | None = None
    modelStatus: str | None = None
    decidedBy: str | None = None
    cause: str | None = None
    model: str | None = None
    references: list[str] = Field(default_factory=list)


class ReportRequest(BaseModel):
    """A shopper's "wrong verdict" report from the extension.

    Product text and verdict only. The extension never sends the user's
    profile or diagnosis.
    """

    name: str | None = Field(default=None, max_length=300)
    url: str | None = Field(default=None, max_length=1000)
    ingredients: str = Field(max_length=10000)
    allergyText: str | None = Field(default=None, max_length=5000)
    verdict: ReportVerdict
    expected: Literal["SAFE", "CAUTION", "UNSAFE", "UNSURE"]
    comment: str | None = Field(default=None, max_length=500)
    extensionVersion: str | None = Field(default=None, max_length=20)


@app.post("/report")
def report(body: ReportRequest):
    """Logs a wrong-verdict report for review.

    Appended to data/reports.jsonl and also printed, so it shows up in the
    Render logs. Render's free-tier disk is wiped on redeploy, so treat the
    file as a working copy, not permanent storage.
    """
    entry = {"received_at": datetime.now(timezone.utc).isoformat(), **body.model_dump()}
    line = json.dumps(entry, ensure_ascii=False)
    print(f"[report] {line}", flush=True)
    REPORTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORTS_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    return {"status": "received"}
