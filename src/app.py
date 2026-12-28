"""Step 3: the API. Send a customer, get a prediction."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


model = joblib.load("models/model.joblib")
with open("models/report.json") as report_file:
    report = json.load(report_file)

FEATURES = report["features"]
LOG = Path("data/predictions.csv")
app = FastAPI(title="Churn predictor")


class Customer(BaseModel):
    customer: dict


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": report["winner"],
        "features": FEATURES,
    }


@app.post("/predict")
def predict(body: Customer):
    unknown = set(body.customer) - set(FEATURES)
    if unknown:
        raise HTTPException(422, f"Unknown columns: {sorted(unknown)}")

    row = pd.DataFrame([body.customer]).reindex(columns=FEATURES)
    chance = float(model.predict_proba(row)[0, 1])
    LOG.parent.mkdir(exist_ok=True)
    new_file = not LOG.exists()

    with open(LOG, "a", newline="") as log_file:
        writer = csv.writer(log_file)
        if new_file:
            writer.writerow(["time", "probability"] + FEATURES)
        writer.writerow(
            [datetime.now(timezone.utc).isoformat(), round(chance, 4)]
            + [row.iloc[0][c] for c in FEATURES]
        )

    return {
        "churn_probability": round(chance, 4),
        "prediction": "likely to leave" if chance >= 0.5 else "likely to stay",
    }
