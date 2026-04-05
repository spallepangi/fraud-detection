"""
config.py — Central configuration for the fraud detection pipeline.

All environment-specific and project-wide settings live here.
Import this module anywhere in the project instead of hardcoding values.
"""

from pathlib import Path

# ── AWS ───────────────────────────────────────────────────────────────────────
AWS_REGION = "us-east-2"
S3_BUCKET = "fraud-detect-skpml"

# ── AWS Service Names ─────────────────────────────────────────────────────────
DYNAMODB_TABLE = "fraud-detection-results"
SNS_TOPIC_NAME = "fraud-alerts"
LAMBDA_FUNCTION_NAME = "fraud-detector"

# ── S3 Key Prefixes ───────────────────────────────────────────────────────────
MODEL_PREFIX = "models/"
RAW_DATA_PREFIX = "raw/"
PROCESSED_DATA_PREFIX = "processed/"

# ── Model Settings ────────────────────────────────────────────────────────────
FRAUD_THRESHOLD = 0.95          # Probability above this → flagged as fraud

# ── Local Paths (relative to project root) ────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed"
