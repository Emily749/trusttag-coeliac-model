"""
Local inference API for the trained model.

    uvicorn serve:app --reload --port 8000

trusttag-coeliac-demo's /api/verdict route calls POST /predict here when
this server is running, and falls back to its own mocked heuristic when
it isn't — see that repo's README for how the two are wired together.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from predict import GlutenModel

app = FastAPI(title="TrustTag Coeliac — trained model server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001"],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)

_model = GlutenModel()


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
