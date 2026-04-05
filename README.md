# Fraud Detection — End-to-End ML System

A fully deployed credit card fraud detection system built in 8 phases: from raw CSV data to a live REST API with real-time XGBoost scoring, DynamoDB persistence, SNS fraud alerts, and CloudWatch monitoring.

This project demonstrates the complete arc of applied ML: data engineering, model development, cloud deployment, and production operations — in a single portfolio piece.

---

## Problem Statement

Credit card fraud affects millions of cardholders annually. The challenge is extreme class imbalance: in this dataset, only **0.17% of transactions are fraudulent** (492 fraud cases in 284,807 transactions). A model that predicts "not fraud" for everything achieves 99.83% accuracy — and catches zero fraud.

The real goal is to maximize **recall** (catch as many fraud cases as possible) while keeping **precision** high enough that legitimate cardholders aren't constantly blocked. This requires careful threshold tuning, imbalanced-class handling (SMOTE), and an anomaly detection signal (Isolation Forest) layered on top of the supervised model.

---

## Architecture

```
                        ┌─────────────────────────────────────────────┐
  Training pipeline     │              AWS Cloud (us-east-2)          │
  (runs once)           │                                              │
                        │                                              │
  creditcard.csv        │   S3 Bucket: fraud-detect-skpml             │
       │                │   ├── raw/creditcard.csv                     │
       ▼                │   ├── processed/train|val|test.csv           │
  src/ingest.py ────────►   └── models/xgboost_model.pkl              │
  src/preprocess.py     │           isolation_forest.pkl               │
  src/train.py          │           scaler.pkl                         │
  src/evaluate.py       │           evaluation_results.json            │
                        │                    │                         │
                        │                    │ (cold start download)   │
  Inference pipeline    │                    ▼                         │
  (every request)       │   Lambda: fraud-detector (Python 3.12)      │
                        │   ├── Loads models from S3 on cold start     │
  POST /score ──────────►   ├── Validates + preprocesses transaction   │
  {Time, Amount,        │   ├── XGBoost predict_proba()                │
   V1..V28}             │   ├── Apply threshold (0.95) → is_fraud      │
                        │   │                                          │
       ┌────────────────┼───┤   Always:                                │
       │                │   ├──► DynamoDB: fraud-detection-results     │
       │   is_fraud=1   │   ├──► CloudWatch: custom metrics            │
       │    only:       │   │                                          │
       │                │   └──► SNS: fraud-alerts (email alert)       │
       │                │                    │                         │
       ▼                │   API Gateway HTTP                           │
  {is_fraud,            │   POST /score  GET /health                   │
   fraud_probability,   │                                              │
   risk_level,          │   CloudWatch:                                │
   transaction_id}      │   ├── Dashboard: fraud-detection-dashboard   │
                        │   └── Alarms: error rate, latency,           │
                        │              silence, fraud rate             │
                        └─────────────────────────────────────────────┘
```

---

## AWS Services Used

| Service | Purpose | Free Tier Limit | Est. Cost @ 1k req/day |
|---------|---------|-----------------|------------------------|
| S3 | Model artifact storage | 5 GB | $0.00 |
| Lambda | Real-time inference | 1M requests, 400K GB-s | $0.00 |
| API Gateway (HTTP) | Public REST endpoint | 1M requests | $0.00 |
| DynamoDB | Prediction results store | 25 GB, 25 WCU | $0.04 |
| SNS | Fraud alert emails | 1M publishes | $0.00 |
| CloudWatch | Monitoring, alarms, custom metrics | 10 custom metrics | $0.90 |
| IAM | Lambda execution role | Free | $0.00 |
| **Total** | | | **~$0.94/month** |

---

## Model Performance

Evaluated on a held-out test set (15% of 283,726 deduplicated transactions).

| Metric | Value | Quality Gate |
|--------|-------|--------------|
| Precision | **0.8387** | >= 0.80 ✓ |
| Recall | **0.7324** | >= 0.70 ✓ |
| F1 | **0.7820** | — |
| ROC-AUC | **0.9718** | >= 0.95 ✓ |
| Threshold | **0.95** | [0.05–0.99] ✓ |
| True Positives | 52 of 71 | — |
| False Positives | 10 | — |
| False Negatives | 19 | — |

The high threshold (0.95) reflects the asymmetric cost: blocking a legitimate transaction (FP) disrupts customers, so we only flag transactions the model is very confident about.

---

## Quick Start

```bash
# 1. Clone and set up
git clone <repo-url>
cd fraud-detection
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Configure AWS credentials
aws configure   # Access Key, Secret, region=us-east-2

# 3. Ingest data (place creditcard.csv.zip one level above project root)
python src/ingest.py

# 4. Run the full training pipeline
python src/preprocess.py
python src/train.py
python src/evaluate.py

# 5. Verify local inference
python src/predict.py

# 6. Deploy to AWS
python infrastructure/run_infrastructure.py

# 7. Test the live API
pytest tests/test_live_api.py -v

# 8. Create monitoring infrastructure
python infrastructure/create_cloudwatch.py
pytest tests/test_monitoring.py -v
```

---

## API Reference

### POST /score — Score a transaction

**Request body** (all 30 fields required):
```json
{
  "Time": 3600.0,
  "Amount": 125.00,
  "V1": 0.0, "V2": 0.0, "V3": 0.0, "V4": 0.0,
  "V5": 0.0, "V6": 0.0, "V7": 0.0, "V8": 0.0,
  "V9": 0.0, "V10": 0.0, "V11": 0.0, "V12": 0.0,
  "V13": 0.0, "V14": 0.0, "V15": 0.0, "V16": 0.0,
  "V17": 0.0, "V18": 0.0, "V19": 0.0, "V20": 0.0,
  "V21": 0.0, "V22": 0.0, "V23": 0.0, "V24": 0.0,
  "V25": 0.0, "V26": 0.0, "V27": 0.0, "V28": 0.0
}
```

**Normal transaction response (200):**
```json
{
  "is_fraud": 0,
  "fraud_probability": 0.082510,
  "risk_level": "LOW",
  "threshold_used": 0.95,
  "model_version": "v1",
  "transaction_id": "1ec6e612-97d0-4e04-bf3e-93f53aad32c2",
  "scored_at": "2026-04-02T04:06:23.415387+00:00"
}
```

**Fraud detected response (200):**
```json
{
  "is_fraud": 1,
  "fraud_probability": 0.973241,
  "risk_level": "HIGH",
  "threshold_used": 0.95,
  "model_version": "v1",
  "transaction_id": "8a22ba1b-acc0-45cf-b30c-608de7b81640",
  "scored_at": "2026-04-02T04:06:24.312891+00:00"
}
```

**Validation error (400):**
```json
{
  "error": "Transaction validation failed: Missing keys: ['V14', 'V28']",
  "is_fraud": null
}
```

### GET /health — Health check

```json
{
  "status": "healthy",
  "model_version": "v1",
  "threshold": 0.95,
  "timestamp": "2026-04-02T04:16:17.469333"
}
```

---

## Project Structure

```
fraud-detection/
├── config.py                      # Central config: AWS names, paths, threshold
├── requirements.txt               # Python dependencies
├── endpoint.txt                   # Live API Gateway URL (not committed)
├── sns_arn.txt / role_arn.txt     # AWS resource ARNs (not committed)
│
├── src/
│   ├── ingest.py                  # Phase 1: Unzip, validate, upload to S3
│   ├── preprocess.py              # Phase 3: Scale, split, SMOTE
│   ├── train.py                   # Phase 4: Train XGBoost + Isolation Forest
│   ├── evaluate.py                # Phase 5: Metrics, threshold tuning
│   ├── predict.py                 # Phase 6: Local inference pipeline
│   └── batch_predict.py           # Phase 6: CSV batch scoring
│
├── lambda/
│   └── handler.py                 # Phase 7+8: Lambda entry point + metrics
│
├── infrastructure/
│   ├── create_dynamodb.py         # DynamoDB table
│   ├── create_sns.py              # SNS topic + email subscription
│   ├── create_lambda_role.py      # IAM execution role
│   ├── create_lambda_layer.py     # Python dependency layer (215 MB)
│   ├── create_lambda.py           # Lambda function deployment
│   ├── create_api_gateway.py      # HTTP API: POST /score, GET /health
│   ├── create_cloudwatch.py       # Dashboard, 4 alarms, drift detection
│   ├── run_infrastructure.py      # Orchestrate all 6 infrastructure steps
│   └── deployment_outputs.json    # ARNs from last deployment
│
├── tests/
│   ├── test_preprocess.py         # Phase 3: SMOTE, splits, class balance
│   ├── test_train.py              # Phase 4: Model artifacts, AUC gate
│   ├── test_evaluate.py           # Phase 5: Quality gates
│   ├── test_predict.py            # Phase 6: Inference invariants
│   ├── test_live_api.py           # Phase 8: Live API integration tests (10)
│   └── test_monitoring.py         # Phase 8: CloudWatch infrastructure tests (4)
│
├── notebooks/
│   ├── eda.ipynb                  # Phase 2: EDA
│   ├── evaluation_report.ipynb    # Phase 5: GO/NO-GO decision
│   ├── inference_demo.ipynb       # Phase 6: Step-by-step scoring walkthrough
│   ├── system_validation.ipynb    # Phase 8: End-to-end proof
│   └── figures/                   # Saved charts
│
├── models/                        # Local artifacts — excluded from git
└── data/                          # Raw/processed data — excluded from git
```

---

## Phase Summary

| Phase | What Was Built | Key Learning |
|-------|---------------|--------------|
| 1 | S3 ingestion pipeline, data validation | Cloud storage, IAM permissions |
| 2 | EDA notebook, distribution plots | 577:1 class imbalance, V14 as top signal |
| 3 | StandardScaler, stratified splits, SMOTE | Training-serving skew, data leakage |
| 4 | XGBoost + Isolation Forest, early stopping | Feature importance, ensemble methods |
| 5 | Threshold tuning, quality gates | Precision-recall tradeoff |
| 6 | predict.py, batch_predict.py, 29 unit tests | Property-based testing, invariants |
| 7 | Lambda, API Gateway, DynamoDB, SNS | Serverless, cold starts, Lambda layers |
| 8 | CloudWatch dashboard, 4 alarms, drift detection | Four golden signals, operational ML |

---

## Known Limitations

1. **2013 European data** — fraud patterns have evolved significantly
2. **PCA anonymization** — V1–V28 cannot be mapped to human-interpretable features
3. **No feedback loop** — model does not learn from outcomes after deployment
4. **Cold start latency** — first Lambda invocation takes 5–8 s
5. **DynamoDB scan for drift** — does not scale past ~25 GB
6. **No fairness audit** — disparate impact has not been assessed

---

## Contributing

- All changes require: `pytest tests/ -v`
- Model changes require evaluation quality gates to pass
- Infrastructure changes go through the `infrastructure/` scripts
- Never commit `data/`, `models/`, `*.pkl`, or `endpoint.txt`

---

*Python 3.12 · XGBoost 3.2 · scikit-learn 1.5 · AWS Lambda · API Gateway · DynamoDB · SNS · CloudWatch*
