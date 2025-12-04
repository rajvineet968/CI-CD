from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import time

# Load Model
model = joblib.load("models/creditcard_fraud_model.pkl")

# FastAPI App
app = FastAPI(title="Credit Card Fraud Detection API")

# Input Schema (Same structure as dataset)
class Transaction(BaseModel):
    Time: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float

@app.get("/")
def home():
    return {"message": "Fraud Detection API is live 🚀"}

from datetime import datetime
import os

LOG_PATH = "logs/predictions.csv"
os.makedirs("logs", exist_ok=True)

@app.post("/predict")
def predict(transaction: Transaction):
    start = time.time()

    df = pd.DataFrame([transaction.dict()])
    probability = model.predict_proba(df)[0][1]
    prediction = int(probability >= 0.5)

    latency = round((time.time() - start) * 1000, 2)

    # ----- Logging for monitoring -----
    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "prediction": prediction,
        "probability": float(probability),
        "latency_ms": latency,
        **transaction.dict()  # store feature data for data drift monitoring
    }

    pd.DataFrame([log_entry]).to_csv(LOG_PATH, mode="a", header=not os.path.exists(LOG_PATH), index=False)

    return {
        "prediction": prediction,
        "fraud_probability": round(probability, 4),
        "latency_ms": latency
    }
