"""
test_predict.py — Unit tests for Phase 6 inference pipeline.

Run:
    pytest tests/test_predict.py -v

These tests verify invariants — properties that must hold for ANY valid input,
not just specific expected outputs. This is the property-based testing mindset.
"""

import csv
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from predict import (
    build_test_transactions,
    load_artifacts,
    predict,
    preprocess_transaction,
    score_transaction,
    validate_transaction,
)


# ─────────────────────────────────────────────────────────────────────────────
# Session-scoped fixtures — load heavy objects once
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def artifacts():
    return load_artifacts()


@pytest.fixture(scope="session")
def test_cases():
    return build_test_transactions()


def _make_normal_txn():
    """Build a minimal valid normal-looking transaction."""
    txn = {"Time": 3600.0, "Amount": 25.0}
    for i in range(1, 29):
        txn[f"V{i}"] = 0.0
    return txn


def _make_suspicious_txn():
    """Build a transaction that looks like the suspicious test case #4."""
    txn = {"Time": 2000.0, "Amount": 2800.0}
    for i in range(1, 29):
        txn[f"V{i}"] = 0.0
    txn.update({"V4": 6.2, "V11": 5.1, "V14": -10.5, "V17": -6.3})
    return txn


# ─────────────────────────────────────────────────────────────────────────────
# Test 1 — valid transaction returns is_fraud as 0 or 1, never None
# ─────────────────────────────────────────────────────────────────────────────

def test_valid_transaction_never_returns_none(artifacts):
    """
    INVARIANT: A valid transaction must always produce is_fraud ∈ {0, 1}.
    None is the error sentinel — it should never appear for valid input.
    """
    txn      = _make_normal_txn()
    features = preprocess_transaction(validate_transaction(txn), artifacts)
    result   = score_transaction(features, artifacts)

    assert result["is_fraud"] in (0, 1), (
        f"is_fraud={result['is_fraud']} — expected 0 or 1 for a valid transaction."
    )
    assert result["is_fraud"] is not None


# ─────────────────────────────────────────────────────────────────────────────
# Test 2 — missing key returns error dict with is_fraud=None
# ─────────────────────────────────────────────────────────────────────────────

def test_missing_key_returns_error():
    """
    INVARIANT: A transaction missing any required key must return
    {'error': ..., 'is_fraud': None} — never crash.
    """
    txn = {"Time": 100.0, "Amount": 50.0}  # missing V1–V28
    result = predict(txn)

    assert result["is_fraud"] is None, "Expected None for invalid transaction."
    assert "error" in result, "Expected 'error' key in result dict."


# ─────────────────────────────────────────────────────────────────────────────
# Test 3 — negative Amount raises validation error
# ─────────────────────────────────────────────────────────────────────────────

def test_negative_amount_raises_validation_error():
    """
    INVARIANT: A transaction with negative Amount must fail validation.
    Negative amounts are physically impossible for a purchase.
    """
    txn = _make_normal_txn()
    txn["Amount"] = -50.0

    with pytest.raises(ValueError, match="negative"):
        validate_transaction(txn)


# ─────────────────────────────────────────────────────────────────────────────
# Test 4 — fraud probability is always between 0 and 1
# ─────────────────────────────────────────────────────────────────────────────

def test_probability_always_in_range(artifacts):
    """
    INVARIANT: fraud_probability must always be ∈ [0.0, 1.0].
    This must hold for any valid input, not just test cases.
    """
    for txn in [_make_normal_txn(), _make_suspicious_txn()]:
        features = preprocess_transaction(validate_transaction(txn), artifacts)
        result   = score_transaction(features, artifacts)
        p        = result["fraud_probability"]
        assert 0.0 <= p <= 1.0, f"Probability {p} is outside [0, 1]."


# ─────────────────────────────────────────────────────────────────────────────
# Test 5 — risk_level is always one of LOW / MEDIUM / HIGH
# ─────────────────────────────────────────────────────────────────────────────

def test_risk_level_always_valid(artifacts):
    """
    INVARIANT: risk_level must always be one of {'LOW', 'MEDIUM', 'HIGH'}.
    Any other value indicates a bug in score_transaction().
    """
    valid_levels = {"LOW", "MEDIUM", "HIGH"}
    for txn in [_make_normal_txn(), _make_suspicious_txn()]:
        features = preprocess_transaction(validate_transaction(txn), artifacts)
        result   = score_transaction(features, artifacts)
        assert result["risk_level"] in valid_levels, (
            f"risk_level='{result['risk_level']}' is not one of {valid_levels}."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Test 6 — model_version key is present in every response
# ─────────────────────────────────────────────────────────────────────────────

def test_model_version_always_present(artifacts):
    """
    INVARIANT: Every prediction response must include model_version.
    This is required for auditability — every decision must be traceable
    to the exact model that made it.
    """
    txn      = _make_normal_txn()
    features = preprocess_transaction(validate_transaction(txn), artifacts)
    result   = score_transaction(features, artifacts)

    assert "model_version" in result, "model_version must be in every response."
    assert result["model_version"] is not None
    assert isinstance(result["model_version"], str)


# ─────────────────────────────────────────────────────────────────────────────
# Test 7 — suspicious txn #4 has higher probability than normal txn #1
# ─────────────────────────────────────────────────────────────────────────────

def test_suspicious_higher_probability_than_normal(artifacts, test_cases):
    """
    ORDERING INVARIANT: The very suspicious transaction (V14=-10.5, V4=6.2)
    must produce a higher fraud probability than the normal small purchase.
    If this fails, the model is not discriminating as expected.
    """
    _, txn1 = test_cases[0]   # Normal small purchase
    _, txn4 = test_cases[3]   # Very suspicious

    def _score(txn):
        f = preprocess_transaction(validate_transaction(dict(txn)), artifacts)
        return score_transaction(f, artifacts)["fraud_probability"]

    p_normal     = _score(txn1)
    p_suspicious = _score(txn4)

    assert p_suspicious > p_normal, (
        f"Expected suspicious txn prob ({p_suspicious:.4f}) > "
        f"normal txn prob ({p_normal:.4f}). "
        "Check model artifact integrity."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 8 — batch_predict processes a CSV and produces output with result columns
# ─────────────────────────────────────────────────────────────────────────────

def test_batch_predict_produces_output():
    """
    batch_predict must process a small CSV without crashing and produce
    an output CSV with the correct result columns appended.
    """
    import importlib.util, types
    spec = importlib.util.spec_from_file_location(
        "batch_predict",
        PROJECT_ROOT / "src" / "batch_predict.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    batch_predict = mod.batch_predict

    # Build a 10-row CSV in a temp directory
    rows = []
    for _ in range(10):
        row = {"Time": 3600.0, "Amount": 25.0}
        for i in range(1, 29):
            row[f"V{i}"] = 0.0
        rows.append(row)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        input_csv  = tmpdir / "sample.csv"
        output_csv = tmpdir / "output.csv"

        # Write sample CSV
        fieldnames = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
        with open(input_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        # Run batch predict
        batch_predict(input_csv, output_csv)

        # Verify output
        assert output_csv.exists(), "Output CSV was not created."
        import pandas as pd
        out_df = pd.read_csv(output_csv)

        assert len(out_df) == 10, f"Expected 10 rows, got {len(out_df)}."
        for col in ["fraud_probability", "is_fraud", "risk_level",
                    "threshold_used", "model_version", "scored_at"]:
            assert col in out_df.columns, f"Missing output column: '{col}'."
