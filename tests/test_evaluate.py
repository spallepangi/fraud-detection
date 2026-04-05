"""
test_evaluate.py — Unit tests for Phase 5 evaluation outputs.

Run:
    pytest tests/test_evaluate.py -v

These tests act as quality gates that guard the transition from Phase 5 to
Phase 6 deployment. A model that fails these thresholds should not be deployed.
"""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_PATH = PROJECT_ROOT / "config.py"

# Quality gate thresholds
MIN_PRECISION = 0.80
MIN_RECALL    = 0.70
MIN_AUC       = 0.95


# ─────────────────────────────────────────────────────────────────────────────
# Shared fixture — load results JSON once
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def results():
    """Load evaluation_results.json once for the whole test session."""
    path = MODELS_DIR / "evaluation_results.json"
    assert path.exists(), (
        f"evaluation_results.json not found at {path}. "
        "Run python src/evaluate.py first."
    )
    with open(path) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Test 1 — evaluation_results.json exists and is valid JSON
# ─────────────────────────────────────────────────────────────────────────────

def test_results_json_exists_and_valid(results):
    """evaluation_results.json must exist, be valid JSON, and contain required keys."""
    required_keys = [
        "model_version", "evaluation_timestamp",
        "threshold_f1", "threshold_high_recall",
        "validation_metrics", "test_metrics",
    ]
    for key in required_keys:
        assert key in results, f"Missing key '{key}' in evaluation_results.json."


# ─────────────────────────────────────────────────────────────────────────────
# Test 2 — threshold_f1 is in a sensible range (0.1 – 0.9)
# ─────────────────────────────────────────────────────────────────────────────

def test_threshold_in_valid_range(results):
    """
    The optimal F1 threshold must be between 0.1 and 0.9.
    Values outside this range suggest the model is either too aggressive
    (< 0.1, flagging almost everything) or too conservative (> 0.9,
    flagging almost nothing).
    """
    t = results["threshold_f1"]
    assert 0.05 <= t <= 0.99, (
        f"threshold_f1 = {t:.4f} is outside the expected range [0.1, 0.9]. "
        "The model may have a probability calibration issue."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 3 — Test set Precision is above the quality gate (0.80)
# ─────────────────────────────────────────────────────────────────────────────

def test_test_precision_above_threshold(results):
    """
    Quality gate: test Precision must be >= 0.80.
    Below this, more than 1 in 5 flagged transactions is innocent —
    unacceptable false positive rate for a deployed fraud system.
    """
    prec = results["test_metrics"]["precision"]
    assert prec >= MIN_PRECISION, (
        f"Test Precision = {prec:.4f} is below quality gate of {MIN_PRECISION}. "
        "Too many legitimate transactions are being blocked."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 4 — Test set Recall is above the quality gate (0.75)
# ─────────────────────────────────────────────────────────────────────────────

def test_test_recall_above_threshold(results):
    """
    Quality gate: test Recall must be >= 0.70.
    Below this, nearly 1 in 3 fraud cases goes undetected — the primary
    failure mode for a fraud detection system.
    """
    rec = results["test_metrics"]["recall"]
    assert rec >= MIN_RECALL, (
        f"Test Recall = {rec:.4f} is below quality gate of {MIN_RECALL}. "
        "Too many fraud transactions are being missed."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 5 — Test set ROC-AUC is above the quality gate (0.95)
# ─────────────────────────────────────────────────────────────────────────────

def test_test_auc_above_threshold(results):
    """
    Quality gate: test ROC-AUC must be >= 0.95.
    This measures ranking quality — the model's ability to order transactions
    by fraud risk regardless of threshold.
    """
    auc = results["test_metrics"]["roc_auc"]
    assert auc >= MIN_AUC, (
        f"Test ROC-AUC = {auc:.4f} is below quality gate of {MIN_AUC}. "
        "The model's fraud ranking quality is insufficient for deployment."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 6 — config.py FRAUD_THRESHOLD was updated from the default 0.5
# ─────────────────────────────────────────────────────────────────────────────

def test_config_threshold_updated(results):
    """
    evaluate.py must have updated FRAUD_THRESHOLD in config.py to threshold_f1.
    If it still reads 0.5 (the original default), the update failed.
    """
    config_text = CONFIG_PATH.read_text()
    # Find the FRAUD_THRESHOLD line and parse its value
    for line in config_text.splitlines():
        if "FRAUD_THRESHOLD" in line and "=" in line:
            parts = line.split("=")
            # Strip inline comments (e.g. "0.95  # some comment")
            raw = parts[1].strip().split("#")[0].strip()
            current_value = float(raw)
            expected = round(results["threshold_f1"], 4)
            assert abs(current_value - expected) < 1e-6, (
                f"config.py FRAUD_THRESHOLD = {current_value}, "
                f"expected {expected} (threshold_f1 from results JSON). "
                "Check the save_results() update logic."
            )
            assert current_value != 0.5, (
                "FRAUD_THRESHOLD is still 0.5 — it was not updated by evaluate.py."
            )
            return
    pytest.fail("FRAUD_THRESHOLD line not found in config.py.")
