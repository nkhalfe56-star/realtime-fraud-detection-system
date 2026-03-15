import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve
import joblib
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Fraud Detection API", version="1.0")

# ── Feature Engineering ────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create transaction risk features."""
    df = df.copy()
    # Time features
    df["hour"] = pd.to_datetime(df["timestamp"]).dt.hour
    df["is_weekend"] = pd.to_datetime(df["timestamp"]).dt.dayofweek >= 5
    df["is_night"] = df["hour"].apply(lambda h: 1 if h < 6 or h >= 22 else 0)
    # Amount features
    df["amount_log"] = np.log1p(df["amount"])
    df["amount_z_score"] = (df["amount"] - df["amount"].mean()) / df["amount"].std()
    # Velocity features (transactions per user per hour window)
    df["txn_count_1h"] = df.groupby("user_id")["amount"].transform("count")
    # Risk score: high amount + night + foreign = more risky
    df["risk_score"] = (
        df["amount_z_score"].clip(-3, 3) +
        df["is_night"] * 2 +
        df["is_weekend"].astype(int)
    )
    return df


# ── Model Training ────────────────────────────────────────────────────────────
FEATURES = ["amount_log", "amount_z_score", "hour", "is_night", "is_weekend", "txn_count_1h", "risk_score"]


def train_models(df: pd.DataFrame):
    df = engineer_features(df)
    X = df[FEATURES].fillna(0)
    y = df["is_fraud"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=42
    )

    # Supervised: Random Forest
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]

    logger.info("\n" + classification_report(y_test, y_pred))
    logger.info(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

    # Unsupervised: Isolation Forest (for anomaly detection)
    iso = IsolationForest(n_estimators=100, contamination=0.01, random_state=42)
    iso.fit(X_scaled)

    joblib.dump(rf, "models/fraud_rf.joblib")
    joblib.dump(iso, "models/fraud_iso.joblib")
    joblib.dump(scaler, "models/scaler.joblib")
    logger.info("Models saved.")


# ── Inference ──────────────────────────────────────────────────────────────────
try:
    rf_model = joblib.load("models/fraud_rf.joblib")
    iso_model = joblib.load("models/fraud_iso.joblib")
    scaler = joblib.load("models/scaler.joblib")
    MODELS_LOADED = True
except FileNotFoundError:
    MODELS_LOADED = False
    logger.warning("Models not found. Train first using train_models().")


class Transaction(BaseModel):
    amount: float
    hour: int
    is_weekend: bool
    is_night: bool
    txn_count_1h: int = 1
    risk_score: Optional[float] = None


class FraudResult(BaseModel):
    is_fraud: bool
    fraud_probability: float
    anomaly_score: float
    risk_level: str


@app.post("/predict", response_model=FraudResult)
def predict_fraud(txn: Transaction):
    if not MODELS_LOADED:
        return FraudResult(is_fraud=False, fraud_probability=0.0, anomaly_score=0.0, risk_level="UNKNOWN")

    amount_log = np.log1p(txn.amount)
    amount_z = (txn.amount - 100) / 50  # simplified z-score
    risk_score = txn.risk_score or (amount_z + int(txn.is_night) * 2 + int(txn.is_weekend))

    features = np.array([[amount_log, amount_z, txn.hour, int(txn.is_night),
                           int(txn.is_weekend), txn.txn_count_1h, risk_score]])
    features_scaled = scaler.transform(features)

    fraud_prob = float(rf_model.predict_proba(features_scaled)[0][1])
    anomaly = float(iso_model.decision_function(features_scaled)[0])
    is_fraud = fraud_prob > 0.5

    risk_level = "HIGH" if fraud_prob > 0.75 else "MEDIUM" if fraud_prob > 0.4 else "LOW"

    return FraudResult(
        is_fraud=is_fraud,
        fraud_probability=round(fraud_prob, 4),
        anomaly_score=round(anomaly, 4),
        risk_level=risk_level,
    )


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": MODELS_LOADED}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8003)
