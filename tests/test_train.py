"""
test_train.py — Unit tests for Phase 4 model training outputs.

Run:
    pytest tests/test_train.py -v

These tests verify the saved artifacts and model quality produced by train.py.
They act as quality gates: the pipeline should not advance to Phase 5 unless
all checks pass.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

PROJECT_ROOT  = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR    = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MIN_ACCEPTABLE_AUC = 0.95  # Quality gate threshold


# ─────────────────────────────────────────────────────────────────────────────
# Shared fixtures — load heavy artifacts once per session
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def val_data():
    """Load validation split once for the whole test session."""
    path = PROCESSED_DIR / "val.csv"
    df   = pd.read_csv(path)
    y    = df["Class"]
    X    = df.drop(columns=["Class"])
    return X, y


@pytest.fixture(scope="session")
def xgb_model():
    """Load the XGBoost model once for the whole test session."""
    path = MODELS_DIR / "xgboost_model.pkl"
    return joblib.load(path)


@pytest.fixture(scope="session")
def iso_model():
    """Load the Isolation Forest model once for the whole test session."""
    path = MODELS_DIR / "isolation_forest.pkl"
    return joblib.load(path)


# ─────────────────────────────────────────────────────────────────────────────
# Test 1 — xgboost_model.pkl exists and is non-empty
# ─────────────────────────────────────────────────────────────────────────────

def test_xgboost_model_exists():
    """xgboost_model.pkl must exist in models/ and have a non-zero file size."""
    path = MODELS_DIR / "xgboost_model.pkl"
    assert path.exists(), f"xgboost_model.pkl not found at {path}."
    assert path.stat().st_size > 1000, "xgboost_model.pkl appears to be empty or corrupted."


# ─────────────────────────────────────────────────────────────────────────────
# Test 2 — isolation_forest.pkl exists and is non-empty
# ─────────────────────────────────────────────────────────────────────────────

def test_isolation_forest_exists():
    """isolation_forest.pkl must exist in models/ and have a non-zero file size."""
    path = MODELS_DIR / "isolation_forest.pkl"
    assert path.exists(), f"isolation_forest.pkl not found at {path}."
    assert path.stat().st_size > 1000, "isolation_forest.pkl appears to be empty or corrupted."


# ─────────────────────────────────────────────────────────────────────────────
# Test 3 — XGBoost predicts valid probabilities (all between 0 and 1)
# ─────────────────────────────────────────────────────────────────────────────

def test_xgboost_probabilities_valid(val_data, xgb_model, iso_model):
    """
    XGBoost predict_proba on a sample of validation data must return
    probabilities strictly between 0 and 1 for all rows.
    """
    X_val, y_val = val_data

    # Add anomaly_score column so features match training shape
    X_sample = X_val.head(200).copy()
    X_sample["anomaly_score"] = iso_model.decision_function(X_sample)

    probs = xgb_model.predict_proba(X_sample)[:, 1]

    assert len(probs) == 200, "Expected 200 probability values."
    assert np.all(probs >= 0.0), "Some probabilities are below 0."
    assert np.all(probs <= 1.0), "Some probabilities are above 1."
    assert not np.any(np.isnan(probs)), "NaN values found in probability output."


# ─────────────────────────────────────────────────────────────────────────────
# Test 4 — Isolation Forest is discriminative (fraud scores < normal scores)
# ─────────────────────────────────────────────────────────────────────────────

def test_isolation_forest_discriminative(val_data, iso_model):
    """
    Fraud transactions should have a lower mean anomaly score than normal
    transactions on the validation set. If this fails, the model is not
    separating fraud from normal — check contamination parameter.
    """
    X_val, y_val = val_data

    scores = iso_model.decision_function(X_val)
    fraud_mean  = scores[y_val.values == 1].mean()
    normal_mean = scores[y_val.values == 0].mean()

    assert fraud_mean < normal_mean, (
        f"Fraud mean score ({fraud_mean:.4f}) is NOT lower than "
        f"normal mean score ({normal_mean:.4f}). "
        "Isolation Forest does not appear to be discriminative."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 5 — Validation AUC is above the quality gate threshold (0.95)
# ─────────────────────────────────────────────────────────────────────────────

def test_validation_auc_above_threshold(val_data, xgb_model, iso_model):
    """
    Model quality gate: validation AUC-ROC must be >= 0.95.
    A model below this threshold should not advance to Phase 5.
    """
    X_val, y_val = val_data

    X_val_scored = X_val.copy()
    X_val_scored["anomaly_score"] = iso_model.decision_function(X_val)

    probs   = xgb_model.predict_proba(X_val_scored)[:, 1]
    auc_roc = roc_auc_score(y_val, probs)

    assert auc_roc >= MIN_ACCEPTABLE_AUC, (
        f"Validation AUC {auc_roc:.4f} is below the quality gate of "
        f"{MIN_ACCEPTABLE_AUC}. Investigate model configuration before advancing."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 6 — Feature importance has the same number of features as X_train
# ─────────────────────────────────────────────────────────────────────────────

def test_feature_importance_shape(val_data, xgb_model):
    """
    The feature importance output should have one entry per feature column.
    If this fails, there is a mismatch between training features and importance
    extraction — likely a column ordering or naming issue.
    """
    X_val, _ = val_data

    # val.csv has 30 features (no anomaly_score yet) — train had 31 (with anomaly_score)
    # We verify that xgboost's booster has importance scores covering all its features
    booster_features = xgb_model.get_booster().feature_names
    assert booster_features is not None, "XGBoost model has no feature names recorded."
    assert len(booster_features) > 0, "Feature names list is empty."

    # All features in the booster should be a superset of val columns
    val_cols = set(X_val.columns.tolist() + ["anomaly_score"])
    booster_set = set(booster_features)
    assert booster_set == val_cols, (
        f"Feature mismatch.\n"
        f"  Booster features : {sorted(booster_set)}\n"
        f"  Expected features: {sorted(val_cols)}"
    )
