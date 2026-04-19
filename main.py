from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np
import joblib
import os
import time

app = FastAPI(
    title="Fraud Detection API",
    description="Real-time banking transaction fraud scoring.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None

@app.on_event("startup")
def load_model():
    global model
    model_path = "fraud_model.pkl"
    if not os.path.exists(model_path):
        raise RuntimeError("Model file 'fraud_model.pkl' not found.")
    model = joblib.load(model_path)
    print("Model loaded successfully.")

class TransactionRequest(BaseModel):
    Time:   float = Field(..., example=-1.35)
    V1:     float = Field(..., example=-1.35)
    V2:     float = Field(..., example=-0.07)
    V3:     float = Field(..., example=2.54)
    V4:     float = Field(..., example=1.38)
    V5:     float = Field(..., example=-0.34)
    V6:     float = Field(..., example=0.46)
    V7:     float = Field(..., example=0.24)
    V8:     float = Field(..., example=0.10)
    V9:     float = Field(..., example=0.36)
    V10:    float = Field(..., example=0.09)
    V11:    float = Field(..., example=-0.55)
    V12:    float = Field(..., example=-0.62)
    V13:    float = Field(..., example=-0.99)
    V14:    float = Field(..., example=-0.31)
    V15:    float = Field(..., example=1.47)
    V16:    float = Field(..., example=-0.47)
    V17:    float = Field(..., example=0.21)
    V18:    float = Field(..., example=0.03)
    V19:    float = Field(..., example=0.40)
    V20:    float = Field(..., example=0.25)
    V21:    float = Field(..., example=-0.02)
    V22:    float = Field(..., example=0.28)
    V23:    float = Field(..., example=-0.11)
    V24:    float = Field(..., example=0.07)
    V25:    float = Field(..., example=0.13)
    V26:    float = Field(..., example=-0.19)
    V27:    float = Field(..., example=0.13)
    V28:    float = Field(..., example=-0.02)
    Amount: float = Field(..., example=149.62)

THRESHOLDS = {"approve_below": 0.40, "review_below": 0.75}

def score_to_verdict(score):
    if score < THRESHOLDS["approve_below"]:
        return "APPROVED", "LOW"
    elif score < THRESHOLDS["review_below"]:
        return "REVIEW", "MEDIUM"
    else:
        return "BLOCKED", "HIGH"

@app.get("/")
def root():
    return {"service": "Fraud Detection API", "status": "running", "model_loaded": model is not None}

@app.get("/health")
def health():
    return {"status": "ok", "model_ready": model is not None}

@app.post("/predict")
def predict(tx: TransactionRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    features = np.array([[
        tx.Time, tx.V1, tx.V2, tx.V3, tx.V4, tx.V5, tx.V6, tx.V7,
        tx.V8, tx.V9, tx.V10, tx.V11, tx.V12, tx.V13, tx.V14,
        tx.V15, tx.V16, tx.V17, tx.V18, tx.V19, tx.V20, tx.V21,
        tx.V22, tx.V23, tx.V24, tx.V25, tx.V26, tx.V27, tx.V28,
        tx.Amount
    ]])

    t0 = time.perf_counter()
    prob = float(model.predict_proba(features)[0][1])
    latency = (time.perf_counter() - t0) * 1000

    verdict, risk = score_to_verdict(prob)

    if verdict == "APPROVED":
        conf = (1.0 - prob / THRESHOLDS["approve_below"]) * 100
    elif verdict == "BLOCKED":
        conf = ((prob - THRESHOLDS["review_below"]) / (1.0 - THRESHOLDS["review_below"])) * 100
    else:
        mid = (THRESHOLDS["approve_below"] + THRESHOLDS["review_below"]) / 2
        conf = max(0, (1.0 - abs(prob - mid) / mid) * 100)

    return {
        "fraud_probability": round(prob, 6),
        "verdict": verdict,
        "risk_level": risk,
        "confidence_pct": round(max(0, min(100, conf)), 1),
        "latency_ms": round(latency, 2),
        "thresholds_used": THRESHOLDS
    }