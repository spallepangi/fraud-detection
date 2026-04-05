"""
handler.py — Phase 7: AWS Lambda Handler

Scores a single credit card transaction via API Gateway → Lambda → XGBoost.
Writes every result to DynamoDB. Publishes SNS alert for fraud detections.

Environment variables (set during Lambda creation):
    S3_BUCKET       : S3 bucket name containing model artifacts
    MODEL_PREFIX    : S3 prefix for model files, e.g. "models/"
    DYNAMODB_TABLE  : DynamoDB table name for storing results
    SNS_TOPIC_ARN   : Full ARN of the SNS topic for fraud alerts
    AWS_REGION      : AWS region, e.g. "us-east-1"

Cold start behaviour:
    On the first invocation Lambda downloads model artifacts from S3 to /tmp.
    Subsequent warm invocations skip the download and reuse the cached objects.
    Typical cold start: ~5–8 s.  Warm: ~50–200 ms.
"""

import json
import os
import time
import traceback
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import boto3
import joblib
import numpy as np
import pandas as pd

# ── Environment variables ─────────────────────────────────────────────────────
S3_BUCKET      = os.environ["S3_BUCKET"]
MODEL_PREFIX   = os.environ.get("MODEL_PREFIX", "models/")
DYNAMODB_TABLE = os.environ["DYNAMODB_TABLE"]
SNS_TOPIC_ARN  = os.environ["SNS_TOPIC_ARN"]
AWS_REGION     = os.environ.get("AWS_REGION", "us-east-1")

# ── Feature column order (must match training in preprocess.py exactly) ───────
FEATURE_COLS  = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
REQUIRED_KEYS = set(FEATURE_COLS)

# ── Module-level artifact cache (persists across warm invocations) ────────────
_artifacts: dict | None = None

# ── AWS clients (created once per container) ──────────────────────────────────
_s3       = boto3.client("s3",       region_name=AWS_REGION)
_dynamodb = boto3.resource("dynamodb", region_name=AWS_REGION)
_sns      = boto3.client("sns",      region_name=AWS_REGION)
_cw       = boto3.client("cloudwatch", region_name=AWS_REGION)


# ─────────────────────────────────────────────────────────────────────────────
# Artifact loading — download from S3 on cold start, reuse on warm start
# ─────────────────────────────────────────────────────────────────────────────

def _load_artifacts() -> dict:
    """
    Download model artifacts from S3 to /tmp on first call.
    Subsequent calls return the cached dict immediately.

    Returns:
        Dict with keys: model, isolation_forest, scaler, threshold, model_version.
    """
    global _artifacts
    if _artifacts is not None:
        return _artifacts

    tmp = Path("/tmp/models")
    tmp.mkdir(exist_ok=True)

    model_files = {
        "model":            "xgboost_model.pkl",
        "isolation_forest": "isolation_forest.pkl",
        "scaler":           "scaler.pkl",
    }

    for key, filename in model_files.items():
        local_path = tmp / filename
        if not local_path.exists():
            s3_key = MODEL_PREFIX + filename
            print(f"[cold-start] Downloading s3://{S3_BUCKET}/{s3_key}")
            _s3.download_file(S3_BUCKET, s3_key, str(local_path))

    # Download evaluation_results.json for threshold and model version
    results_local = tmp / "evaluation_results.json"
    if not results_local.exists():
        _s3.download_file(
            S3_BUCKET,
            MODEL_PREFIX + "evaluation_results.json",
            str(results_local),
        )

    with open(results_local) as f:
        eval_results = json.load(f)

    _artifacts = {
        "model":            joblib.load(tmp / "xgboost_model.pkl"),
        "isolation_forest": joblib.load(tmp / "isolation_forest.pkl"),
        "scaler":           joblib.load(tmp / "scaler.pkl"),
        "threshold":        eval_results["threshold_f1"],
        "model_version":    eval_results["model_version"],
    }

    print(
        f"[cold-start] Artifacts loaded — "
        f"version={_artifacts['model_version']}  "
        f"threshold={_artifacts['threshold']}"
    )
    return _artifacts


# ─────────────────────────────────────────────────────────────────────────────
# Prediction pipeline — validate → preprocess → score
# ─────────────────────────────────────────────────────────────────────────────

def _validate(transaction: dict) -> None:
    """
    Raise ValueError if the transaction dict is missing keys or has bad values.

    Checks:
      - All 30 required keys present (Time, Amount, V1–V28)
      - All values are finite numbers (not None, not NaN)
      - Amount ≥ 0 and Time ≥ 0
    """
    errors = []

    missing = REQUIRED_KEYS - set(transaction.keys())
    if missing:
        errors.append(f"Missing keys: {sorted(missing)}")

    for key in REQUIRED_KEYS & set(transaction.keys()):
        val = transaction[key]
        if val is None:
            errors.append(f"'{key}' is None — must be numeric")
        elif not isinstance(val, (int, float)):
            errors.append(
                f"'{key}' = {val!r} is not numeric (got {type(val).__name__})"
            )
        elif np.isnan(float(val)):
            errors.append(f"'{key}' is NaN")

    if "Amount" in transaction and isinstance(transaction.get("Amount"), (int, float)):
        if float(transaction["Amount"]) < 0:
            errors.append(f"Amount = {transaction['Amount']} is negative — must be ≥ 0")

    if "Time" in transaction and isinstance(transaction.get("Time"), (int, float)):
        if float(transaction["Time"]) < 0:
            errors.append(f"Time = {transaction['Time']} is negative — must be ≥ 0")

    if errors:
        raise ValueError("Transaction validation failed: " + "; ".join(errors))


def _preprocess(transaction: dict, artifacts: dict) -> pd.DataFrame:
    """
    Apply the same preprocessing as training:
      1. Build DataFrame in the exact training column order
      2. Scale Amount and Time using the fitted StandardScaler (never refit)
      3. Append Isolation Forest anomaly score

    Returns:
        Single-row DataFrame ready for model.predict_proba().
    """
    scaler = artifacts["scaler"]
    iso    = artifacts["isolation_forest"]

    row = pd.DataFrame(
        [{col: transaction[col] for col in FEATURE_COLS}],
        columns=FEATURE_COLS,
    )
    row[["Amount", "Time"]] = scaler.transform(row[["Amount", "Time"]])
    row["anomaly_score"]    = iso.decision_function(row)
    return row


def _score(features: pd.DataFrame, artifacts: dict) -> dict:
    """
    Run XGBoost predict_proba and apply the classification threshold.

    Returns:
        Dict with: is_fraud, fraud_probability, risk_level,
                   threshold_used, model_version.
    """
    model     = artifacts["model"]
    threshold = artifacts["threshold"]
    version   = artifacts["model_version"]

    prob     = float(model.predict_proba(features)[0, 1])
    is_fraud = int(prob >= threshold)

    if prob >= threshold:
        risk_level = "HIGH"
    elif prob >= 0.3:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return {
        "is_fraud":          is_fraud,
        "fraud_probability": round(prob, 6),
        "risk_level":        risk_level,
        "threshold_used":    threshold,
        "model_version":     version,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Persistence — DynamoDB write + SNS alert
# ─────────────────────────────────────────────────────────────────────────────

def _write_dynamodb(
    transaction_id: str,
    transaction: dict,
    result: dict,
    scored_at: str,
) -> None:
    """
    Write the scoring result to DynamoDB.

    DynamoDB does not support Python floats — all decimals are converted to
    the Decimal type via str() to avoid floating-point precision issues.
    """
    table = _dynamodb.Table(DYNAMODB_TABLE)
    table.put_item(Item={
        "transaction_id":    transaction_id,
        "scored_at":         scored_at,
        "is_fraud":          result["is_fraud"],
        "fraud_probability": Decimal(str(result["fraud_probability"])),
        "risk_level":        result["risk_level"],
        "threshold_used":    Decimal(str(result["threshold_used"])),
        "model_version":     result["model_version"],
        "amount":            Decimal(str(transaction.get("Amount", 0))),
        "time_seconds":      Decimal(str(transaction.get("Time", 0))),
    })


def _publish_fraud_alert(
    transaction_id: str,
    transaction: dict,
    result: dict,
    scored_at: str,
) -> None:
    """Publish a plaintext fraud alert to the SNS topic."""
    amount = transaction.get("Amount", "N/A")
    amount_str = f"€{amount:.2f}" if isinstance(amount, (int, float)) else str(amount)

    message = "\n".join([
        "FRAUD ALERT — Suspicious transaction flagged by the fraud detection model.",
        "",
        f"Transaction ID : {transaction_id}",
        f"Scored at      : {scored_at}",
        f"Amount         : {amount_str}",
        f"P(fraud)       : {result['fraud_probability']:.6f}",
        f"Risk level     : {result['risk_level']}",
        f"Threshold used : {result['threshold_used']}",
        f"Model version  : {result['model_version']}",
        "",
        "Review this transaction in the DynamoDB console or query by transaction_id.",
    ])

    _sns.publish(
        TopicArn=SNS_TOPIC_ARN,
        Subject=f"Fraud Detected — {transaction_id}",
        Message=message,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Custom CloudWatch metrics
# ─────────────────────────────────────────────────────────────────────────────

def _emit_metrics(is_fraud: int, latency_ms: float) -> None:
    """
    Emit three custom CloudWatch metrics after every scored transaction.

    Metrics (namespace: FraudDetection):
      fraud_flagged       — 1 if flagged as fraud, else 0
      total_scored        — always 1 (counts invocations)
      inference_latency_ms — end-to-end handler latency in milliseconds

    WHY CUSTOM METRICS:
    AWS/Lambda built-in metrics (Invocations, Duration, Errors) tell you
    about Lambda health.  Custom metrics in the FraudDetection namespace
    tell you about MODEL behaviour — fraud rate, latency per prediction.
    These are different concerns and both matter in production.

    COST NOTE:
    Custom CloudWatch metrics cost $0.30 per metric per month (outside
    free tier).  We emit 3 metrics → ~$0.90/month regardless of traffic
    volume.  The per-request cost is nearly zero; it is the metric
    dimension count that drives billing.

    Wrapped in try/except: metric emission must never block the response.
    A CloudWatch API hiccup should not fail a scoring request.
    """
    try:
        _cw.put_metric_data(
            Namespace="FraudDetection",
            MetricData=[
                {
                    "MetricName": "fraud_flagged",
                    "Value":      float(is_fraud),
                    "Unit":       "Count",
                },
                {
                    "MetricName": "total_scored",
                    "Value":      1.0,
                    "Unit":       "Count",
                },
                {
                    "MetricName": "inference_latency_ms",
                    "Value":      latency_ms,
                    "Unit":       "Milliseconds",
                },
            ],
        )
    except Exception as exc:
        print(f"[metrics] WARNING: failed to emit CloudWatch metrics: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# API Gateway response builder
# ─────────────────────────────────────────────────────────────────────────────

def _response(status_code: int, body: dict) -> dict:
    """
    Build a valid API Gateway proxy integration response.

    The body must be a JSON string (not a dict) — API Gateway requires this.
    """
    return {
        "statusCode": status_code,
        "headers":    {"Content-Type": "application/json"},
        "body":       json.dumps(body),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Lambda entry point
# ─────────────────────────────────────────────────────────────────────────────

def lambda_handler(event: dict, context) -> dict:
    """
    Main Lambda handler.

    Expected request: POST /score with JSON body containing:
        Time, Amount, V1, V2, ..., V28

    Successful response (200):
        {
            "is_fraud": 0 or 1,
            "fraud_probability": float,
            "risk_level": "LOW" | "MEDIUM" | "HIGH",
            "threshold_used": float,
            "model_version": str,
            "transaction_id": str (UUID),
            "scored_at": str (ISO-8601 UTC)
        }

    Validation error (400):
        {"error": "...", "is_fraud": null}

    Internal error (500):
        {"error": "internal_error", "is_fraud": null}
    """
    try:
        # ── Health check (GET /health) ────────────────────────────────────────
        http_method = event.get("requestContext", {}).get("http", {}).get("method", "POST")
        if http_method == "GET":
            artifacts = _load_artifacts()
            return {
                "statusCode": 200,
                "body": json.dumps({
                    "status": "healthy",
                    "model_version": artifacts["model_version"],
                    "threshold": float(artifacts["threshold"]),
                    "timestamp": datetime.utcnow().isoformat()
                })
            }

        # ── Track handler start time for latency metric ───────────────────────
        _handler_start = time.perf_counter()

        # ── Parse request body ────────────────────────────────────────────────
        raw_body = event.get("body", "{}")
        if isinstance(raw_body, str):
            transaction = json.loads(raw_body)
        else:
            transaction = raw_body or {}

        print(
            f"[request] Amount={transaction.get('Amount', '?')}  "
            f"V14={transaction.get('V14', '?')}"
        )

        # ── Load artifacts (cached after first call) ──────────────────────────
        artifacts = _load_artifacts()

        # ── Validate ──────────────────────────────────────────────────────────
        try:
            _validate(transaction)
        except ValueError as exc:
            return _response(400, {"error": str(exc), "is_fraud": None})

        # ── Preprocess and score ──────────────────────────────────────────────
        features       = _preprocess(transaction, artifacts)
        result         = _score(features, artifacts)
        transaction_id = str(uuid.uuid4())
        scored_at      = datetime.now(timezone.utc).isoformat()

        result["transaction_id"] = transaction_id
        result["scored_at"]      = scored_at

        # ── Persist to DynamoDB ───────────────────────────────────────────────
        _write_dynamodb(transaction_id, transaction, result, scored_at)

        # ── Alert if fraud ────────────────────────────────────────────────────
        if result["is_fraud"] == 1:
            _publish_fraud_alert(transaction_id, transaction, result, scored_at)
            print(f"[alert] SNS fraud alert published — {transaction_id}")

        # ── Emit custom CloudWatch metrics ────────────────────────────────────
        _latency_ms = (time.perf_counter() - _handler_start) * 1000
        _emit_metrics(result["is_fraud"], _latency_ms)

        print(
            f"[result] prob={result['fraud_probability']:.6f}  "
            f"risk={result['risk_level']}  is_fraud={result['is_fraud']}  "
            f"id={transaction_id}  latency={_latency_ms:.0f}ms"
        )

        return _response(200, result)

    except Exception:
        traceback.print_exc()
        return _response(500, {"error": "internal_error", "is_fraud": None})
