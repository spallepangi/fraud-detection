"""
test_preprocess.py — Unit tests for the Phase 3 preprocessing pipeline.

Run:
    pytest tests/test_preprocess.py -v

These tests verify the output of preprocess.py, not the functions themselves
directly. They treat the saved files as the contract: if the files look right,
the pipeline ran correctly.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR    = PROJECT_ROOT / "models"
RAW_CSV       = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"

ORIGINAL_FRAUD_RATE = 0.001727  # ~0.1727% — from Phase 1 / Phase 2 EDA


# ─────────────────────────────────────────────────────────────────────────────
# Test 1 — scaler.pkl exists
# ─────────────────────────────────────────────────────────────────────────────

def test_scaler_exists():
    """scaler.pkl must exist in models/ after preprocessing."""
    scaler_path = MODELS_DIR / "scaler.pkl"
    assert scaler_path.exists(), (
        f"scaler.pkl not found at {scaler_path}. "
        "Run python src/preprocess.py first."
    )
    assert scaler_path.stat().st_size > 0, "scaler.pkl is empty."


# ─────────────────────────────────────────────────────────────────────────────
# Test 2 — train.csv has MORE rows than the original dataset (SMOTE effect)
# ─────────────────────────────────────────────────────────────────────────────

def test_train_has_more_rows_than_original():
    """
    SMOTE synthetically creates fraud examples, so train.csv should have
    significantly more rows than 70% of the original dataset.
    70% of 284,807 ≈ 199,365 rows before SMOTE.
    After SMOTE the two classes are balanced, so train rows ≈ 2 × 199,315 normal rows.
    """
    train_path = PROCESSED_DIR / "train.csv"
    assert train_path.exists(), "train.csv not found."

    original_rows = len(pd.read_csv(RAW_CSV, usecols=["Class"]))
    train_rows    = len(pd.read_csv(train_path, usecols=["Class"]))

    # train.csv should have more rows than 70% of original (before SMOTE)
    baseline = original_rows * 0.70
    assert train_rows > baseline, (
        f"train.csv has {train_rows:,} rows, expected more than {baseline:,.0f} "
        "(SMOTE should have added synthetic fraud examples)."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 3 — val.csv and test.csv maintain original fraud rate (±0.5 pp)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("split_name", ["val", "test"])
def test_stratified_fraud_rate(split_name):
    """
    Stratified splitting should preserve the original fraud rate in val and test.
    We allow ±0.5 percentage points tolerance.
    """
    path = PROCESSED_DIR / f"{split_name}.csv"
    assert path.exists(), f"{split_name}.csv not found."

    df         = pd.read_csv(path, usecols=["Class"])
    actual_pct = df["Class"].mean() * 100
    expected   = ORIGINAL_FRAUD_RATE * 100          # ~0.1727%
    tolerance  = 0.5                                 # percentage points

    assert abs(actual_pct - expected) <= tolerance, (
        f"{split_name}.csv fraud rate is {actual_pct:.4f}%, "
        f"expected {expected:.4f}% ± {tolerance}pp. "
        "Check that stratify=y was used in train_test_split."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 4 — No null values in any saved split
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("split_name", ["train", "val", "test"])
def test_no_nulls(split_name):
    """All three processed splits must be completely free of null values."""
    path = PROCESSED_DIR / f"{split_name}.csv"
    assert path.exists(), f"{split_name}.csv not found."

    df         = pd.read_csv(path)
    null_total = df.isnull().sum().sum()

    assert null_total == 0, (
        f"{split_name}.csv contains {null_total:,} null values. "
        "This should have been caught in check_data_quality()."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 5 — Class column in val.csv and test.csv contains only 0 and 1
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("split_name", ["val", "test"])
def test_class_values_valid(split_name):
    """
    val.csv and test.csv are real (non-SMOTE) data.
    Their Class column must contain exactly {0, 1} — no other values.
    """
    path = PROCESSED_DIR / f"{split_name}.csv"
    assert path.exists(), f"{split_name}.csv not found."

    df             = pd.read_csv(path, usecols=["Class"])
    unique_classes = set(df["Class"].unique())

    assert unique_classes == {0, 1}, (
        f"{split_name}.csv Class column contains unexpected values: {unique_classes}. "
        "Expected only 0 and 1."
    )
