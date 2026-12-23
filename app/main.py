"""The website. Start with:  uvicorn app.main:app --reload"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from cardiasense.data import CHOICES, LABELS
from cardiasense.model import explain, train_for_app

state = {}

@asynccontextmanager
async def lifespan(app):
    state["model"], state["average"] = train_for_app()     # a few seconds for 302 rows
    yield

app = FastAPI(title="CardiaSense", lifespan=lifespan)

class Patient(BaseModel):
    """Limits stop impossible values; ca and thal may be left unknown."""
    age: int = Field(ge=29, le=77)          # the range the model has actually seen
    sex: Literal[0, 1]
    cp: Literal[0, 1, 2, 3]
    trestbps: int = Field(ge=80, le=220)
    chol: int = Field(ge=100, le=600)
    fbs: Literal[0, 1]
    restecg: Literal[0, 1, 2]
    thalach: int = Field(ge=60, le=220)
    exang: Literal[0, 1]
    oldpeak: float = Field(ge=0, le=6.5)
    slope: Literal[0, 1, 2]
    ca: Literal[0, 1, 2, 3] | None = None
    thal: Literal[1, 2, 3] | None = None

@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/api/predict")
def predict(patient: Patient):       # nothing is stored or logged
    row = pd.DataFrame([patient.model_dump()]).astype(float)
    probability = float(state["model"].predict_proba(row)[0, 1])
    pushes = explain(state["model"], state["average"], row)
    reasons = []
    for name, amount in sorted(pushes.items(), key=lambda kv: -abs(kv[1]))[:5]:
        value = getattr(patient, name)
        if value is None:
            shown = "Not known"
        else:
            shown = CHOICES.get(name, {}).get(value, value)
        reasons.append({"label": LABELS[name], "value": shown, "push": round(amount, 3)})
    return {"probability": round(probability, 3), "reasons": reasons}
