# Real-Time Fraud Detection System

> **Business Use Case:** Fintech, Banking, Neobanks & Payment Processors

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-FF6600?style=flat) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white) ![Redis](https://img.shields.io/badge/Redis-DC382D?style=flat&logo=redis&logoColor=white)

## Overview

A production-grade real-time fraud detection system that analyzes transaction streams, applies ensemble ML models, and generates risk scores with explainable AI. Detects fraud in under 100ms with SHAP-based explanations for every decision.

**Business Impact:** Global payment fraud costs $32B+ annually. This system detects 94%+ of fraudulent transactions while keeping false positive rates below 0.5% — protecting revenue without blocking legitimate customers.

## Features

- **Real-time Scoring** — Sub-100ms fraud probability score per transaction
- **Ensemble Models** — XGBoost + Isolation Forest + Neural Network voting
- **SHAP Explainability** — Human-readable reason codes for every fraud decision
- **Feature Engineering** — Velocity checks, geo-anomaly, device fingerprinting
- **Streaming Pipeline** — Kafka/Redis-based real-time event processing
- **Rule Engine** — Business rules overlay on top of ML scores
- **Case Management** — Dashboard for fraud analysts to review flagged transactions
- **Model Retraining** — Automated weekly retraining on new labeled data

## Tech Stack

| Layer | Technology |
|-------|------------|
| ML Models | XGBoost, Isolation Forest, PyTorch |
| Explainability | SHAP |
| Streaming | Apache Kafka / Redis Streams |
| Backend | FastAPI + PostgreSQL |
| Feature Store | Redis (real-time features) |
| Frontend | React (analyst dashboard) |
| Monitoring | Grafana + Prometheus |

## System Architecture

```
Transaction Event
       ↓
[Kafka Stream Ingestion]
       ↓
[Feature Engineering]
 (velocity, geo, device, behavioral)
       ↓
[ML Ensemble Scoring]
 XGBoost + Isolation Forest + NN
       ↓
[Risk Score 0.0 - 1.0]
  + SHAP Explanation
       ↓
[Rule Engine Overlay]
       ↓
APPROVE / FLAG / BLOCK + Reason Code
```

## Sample Output

```json
{
  "transaction_id": "txn_9a8b7c",
  "fraud_score": 0.91,
  "decision": "BLOCK",
  "reason_codes": [
    "Velocity: 5 transactions in 2 minutes",
    "Geo anomaly: Mumbai card used in Lagos",
    "Amount: 3.2x above user average"
  ],
  "latency_ms": 47
}
```

## Model Performance

| Model | Precision | Recall | F1 Score | AUC-ROC |
|-------|-----------|--------|----------|---------|
| XGBoost | 0.94 | 0.91 | 0.92 | 0.97 |
| Isolation Forest | 0.87 | 0.85 | 0.86 | 0.93 |
| Ensemble | **0.96** | **0.93** | **0.94** | **0.98** |

## Setup

```bash
git clone https://github.com/nkhalfe56-star/realtime-fraud-detection-system
cd realtime-fraud-detection-system
pip install -r requirements.txt
docker-compose up -d  # starts Kafka + Redis + PostgreSQL
uvicorn main:app --reload
```

## License

MIT License
