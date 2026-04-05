"""
predict.py — Phase 6: Local Inference

Scores a single credit card transaction through the full trained pipeline:
  1. Load all model artifacts (XGBoost, Isolation Forest, StandardScaler)
  2. Validate the incoming transaction dict
  3. Preprocess exactly as done in training (scale → anomaly score → column order)
  4. Score with XGBoost and apply threshold
  5. Return a structured prediction result

The predict() function is the single public interface — it never raises;
it always returns a dict so callers can handle errors gracefully.

Run:
    python src/predict.py
"""

import json
import sys
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

# ── Exact column order used during training (must match preprocess.py) ────────
FEATURE_COLS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)
REQUIRED_KEYS = set(FEATURE_COLS)


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 1 — load_artifacts
# ─────────────────────────────────────────────────────────────────────────────

def load_artifacts(model_dir: Path = None) -> dict:
    """
    Load all model artifacts and evaluation metadata from disk.

    Args:
        model_dir: Directory containing the .pkl and .json files.
                   Defaults to PROJECT_ROOT / 'models'.

    Returns:
        Dict with keys: model, isolation_forest, scaler,
                        threshold, model_version.

    Raises:
        FileNotFoundError: If any required artifact is missing.
    """
    if model_dir is None:
        model_dir = PROJECT_ROOT / "models"

    files = {
        "model":             model_dir / "xgboost_model.pkl",
        "isolation_forest":  model_dir / "isolation_forest.pkl",
        "scaler":            model_dir / "scaler.pkl",
    }

    artifacts = {}
    for key, path in files.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Artifact not found: {path}\n"
                "Run src/train.py first to generate all model artifacts."
            )
        artifacts[key] = joblib.load(path)
        print(f"  Loaded {key:<20} → {type(artifacts[key]).__name__}")

    # Load threshold and version from evaluation results
    results_path = model_dir / "evaluation_results.json"
    if results_path.exists():
        with open(results_path) as f:
            results = json.load(f)
        artifacts["threshold"]     = results["threshold_f1"]
        artifacts["model_version"] = results["model_version"]
    else:
        # Fall back to config value if JSON not present
        artifacts["threshold"]     = config.FRAUD_THRESHOLD
        artifacts["model_version"] = "unknown"

    print(f"  Model version  : {artifacts['model_version']}")
    print(f"  Threshold (F1) : {artifacts['threshold']}")
    return artifacts


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 2 — validate_transaction
# ─────────────────────────────────────────────────────────────────────────────

def validate_transaction(transaction: dict) -> dict:
    """
    Validate that a transaction dict has all required keys with valid values.

    Required keys: Time, Amount, V1–V28 (30 keys total).

    Args:
        transaction: Raw transaction as a Python dict.

    Returns:
        The validated transaction dict (unchanged if valid).

    Raises:
        ValueError: With a precise message listing every problem found.
    """
    errors = []

    # ── Missing keys ──────────────────────────────────────────────────────────
    missing = REQUIRED_KEYS - set(transaction.keys())
    if missing:
        errors.append(f"Missing keys: {sorted(missing)}")

    # ── Type and value checks (only on keys that are present) ─────────────────
    present_keys = REQUIRED_KEYS & set(transaction.keys())
    for key in present_keys:
        val = transaction[key]
        if val is None:
            errors.append(f"'{key}' is None — must be numeric.")
        elif not isinstance(val, (int, float)):
            errors.append(f"'{key}' = {val!r} is not numeric (got {type(val).__name__}).")
        elif np.isnan(float(val)):
            errors.append(f"'{key}' is NaN.")

    # ── Domain checks ─────────────────────────────────────────────────────────
    if "Amount" in transaction and transaction["Amount"] is not None:
        try:
            if float(transaction["Amount"]) < 0:
                errors.append(f"Amount = {transaction['Amount']} is negative — must be ≥ 0.")
        except (TypeError, ValueError):
            pass  # already caught above

    if "Time" in transaction and transaction["Time"] is not None:
        try:
            if float(transaction["Time"]) < 0:
                errors.append(f"Time = {transaction['Time']} is negative — must be ≥ 0.")
        except (TypeError, ValueError):
            pass

    if errors:
        raise ValueError("Transaction validation failed:\n  " + "\n  ".join(errors))

    print(f"  Transaction validated ✓  (Amount=€{transaction['Amount']:.2f}, "
          f"Time={transaction['Time']}s)")
    return transaction


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 3 — preprocess_transaction
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_transaction(transaction: dict, artifacts: dict) -> pd.DataFrame:
    """
    Apply identical preprocessing to a single transaction as was applied
    during training: correct column order → scale Amount/Time → add anomaly score.

    Args:
        transaction: Validated transaction dict.
        artifacts:   Loaded artifacts dict from load_artifacts().

    Returns:
        Single-row DataFrame ready for model.predict_proba().
    """
    scaler = artifacts["scaler"]
    iso    = artifacts["isolation_forest"]

    # ── Step 1: Build DataFrame in exact training column order ────────────────
    row = pd.DataFrame([{col: transaction[col] for col in FEATURE_COLS}],
                       columns=FEATURE_COLS)

    # ── Step 2: Scale Amount and Time only — DO NOT refit ─────────────────────
    row[["Amount", "Time"]] = scaler.transform(row[["Amount", "Time"]])

    # ── Step 3: Append anomaly score using the trained Isolation Forest ────────
    row["anomaly_score"] = iso.decision_function(row)

    print(f"  After scaling — Time: {row['Time'].iloc[0]:.4f}  "
          f"Amount: {row['Amount'].iloc[0]:.4f}  "
          f"anomaly_score: {row['anomaly_score'].iloc[0]:.4f}")

    return row


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 4 — score_transaction
# ─────────────────────────────────────────────────────────────────────────────

def score_transaction(preprocessed_features: pd.DataFrame, artifacts: dict) -> dict:
    """
    Run XGBoost inference and apply the classification threshold.

    Args:
        preprocessed_features: Single-row DataFrame from preprocess_transaction().
        artifacts:             Loaded artifacts dict.

    Returns:
        Dict with keys: is_fraud, fraud_probability, risk_level,
                        threshold_used, model_version.
    """
    model     = artifacts["model"]
    threshold = artifacts["threshold"]
    version   = artifacts["model_version"]

    prob     = float(model.predict_proba(preprocessed_features)[0, 1])
    is_fraud = int(prob >= threshold)

    if prob < 0.3:
        risk_level = "LOW"
    elif prob < threshold:
        risk_level = "MEDIUM"
    else:
        risk_level = "HIGH"

    return {
        "is_fraud":         is_fraud,
        "fraud_probability": round(prob, 6),
        "risk_level":        risk_level,
        "threshold_used":    threshold,
        "model_version":     version,
    }


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 5 — predict  (single public interface)
# ─────────────────────────────────────────────────────────────────────────────

def predict(transaction: dict, model_dir: Path = None) -> dict:
    """
    Score a single transaction end-to-end. Never raises — always returns a dict.

    On validation failure: returns {'error': ..., 'is_fraud': None}.
    On unexpected error:   returns {'error': 'unexpected_error', 'is_fraud': None}.

    Args:
        transaction: Raw transaction dict (Time, Amount, V1–V28).
        model_dir:   Optional path to model artifact directory.

    Returns:
        Prediction dict or error dict.
    """
    try:
        artifacts = load_artifacts(model_dir)
        validated = validate_transaction(transaction)
        features  = preprocess_transaction(validated, artifacts)
        result    = score_transaction(features, artifacts)
        print(f"  → fraud_probability={result['fraud_probability']:.6f}  "
              f"risk={result['risk_level']}  is_fraud={result['is_fraud']}")
        return result

    except ValueError as e:
        return {"error": str(e), "is_fraud": None}

    except Exception:
        traceback.print_exc()
        return {"error": "unexpected_error", "is_fraud": None}


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 6 — build_test_transactions
# ─────────────────────────────────────────────────────────────────────────────

def build_test_transactions() -> list:
    """
    Build 8 test transactions covering a range of risk scenarios.

    V14 is the single strongest fraud predictor (highest gain in Phase 4).
    Very negative V14 values are highly associated with fraud in this dataset.

    Returns:
        List of 8 transaction dicts.
    """
    def _zeros():
        """Helper: all V features near zero (typical normal transaction)."""
        return {f"V{i}": round(np.random.uniform(-0.3, 0.3), 4)
                for i in range(1, 29)}

    np.random.seed(0)  # reproducible V-feature values

    transactions = [
        # 1 — Normal small purchase
        {**_zeros(), "Amount": 12.50, "Time": 3600,
         "scenario": "Normal small purchase"},

        # 2 — Normal large purchase
        {**_zeros(), "Amount": 450.00, "Time": 50000,
         "scenario": "Normal large purchase"},

        # 3 — Suspicious (strong fraud signals in top features)
        {**_zeros(), "V4": 4.5, "V11": 3.8, "V14": -8.2, "V17": -4.1,
         "Amount": 1200.00, "Time": 7200,
         "scenario": "Suspicious — negative V14, high V4"},

        # 4 — Very suspicious (extreme feature values)
        {**_zeros(), "V4": 6.2, "V11": 5.1, "V14": -10.5, "V17": -6.3,
         "Amount": 2800.00, "Time": 2000,
         "scenario": "Very suspicious — extreme V14/V4"},

        # 5 — Borderline (mixed signals)
        {**_zeros(), "V4": 1.2, "V14": -2.1,
         "Amount": 380.00, "Time": 86000,
         "scenario": "Borderline — mild negative V14"},

        # 6 — Late-night card test charge
        {**_zeros(), "V4": 3.1, "V14": -5.2,
         "Amount": 1.00, "Time": 10800,
         "scenario": "Card-test charge — tiny amount, bad V14"},

        # 7 — Normal recurring subscription
        {**_zeros(), "Amount": 9.99, "Time": 72000,
         "scenario": "Normal recurring subscription"},

        # 8 — High-value normal (e.g. business expense)
        {**_zeros(), "Amount": 3200.00, "Time": 45000,
         "scenario": "High-value normal — business expense"},
    ]

    # Strip the scenario key before returning (predict() doesn't need it)
    clean = []
    for t in transactions:
        scenario = t.pop("scenario")
        clean.append((scenario, t))
    return clean


# ─────────────────────────────────────────────────────────────────────────────
# MAIN BLOCK
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Phase 6 — Local Inference Test")
    print("=" * 60)

    # Load artifacts once — reuse across all 8 transactions
    print("\nLoading artifacts ...")
    artifacts = load_artifacts()

    test_cases = build_test_transactions()
    summary_rows = []
    total_start  = time.perf_counter()

    for idx, (scenario, txn) in enumerate(test_cases, 1):
        print(f"\n{'─'*60}")
        print(f"  Transaction {idx}: {scenario}")
        print(f"  Amount=€{txn['Amount']:.2f}  "
              f"V14={txn.get('V14', 'n/a')}  "
              f"V4={txn.get('V4', 'n/a')}")

        t0 = time.perf_counter()
        try:
            validated = validate_transaction(txn)
            features  = preprocess_transaction(validated, artifacts)
            result    = score_transaction(features, artifacts)
        except ValueError as e:
            result = {"error": str(e), "is_fraud": None,
                      "fraud_probability": None, "risk_level": "ERROR"}

        ms = (time.perf_counter() - t0) * 1000

        print(f"  fraud_probability : {result.get('fraud_probability', 'N/A')}")
        print(f"  risk_level        : {result.get('risk_level', 'N/A')}")
        print(f"  is_fraud          : {result.get('is_fraud', 'N/A')}")
        print(f"  inference time    : {ms:.2f} ms")

        summary_rows.append({
            "Txn": idx,
            "Scenario":    scenario[:38],
            "Amount":      f"€{txn['Amount']:.2f}",
            "P(fraud)":    f"{result.get('fraud_probability', 'err'):.6f}"
                           if result.get("fraud_probability") is not None else "err",
            "Risk":        result.get("risk_level", "ERR"),
            "Fraud?":      "YES ⚠" if result.get("is_fraud") == 1 else
                           ("NO  ✓" if result.get("is_fraud") == 0 else "ERR"),
            "ms":          f"{ms:.1f}",
        })

    total_ms  = (time.perf_counter() - total_start) * 1000
    avg_ms    = total_ms / len(test_cases)

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  SUMMARY TABLE")
    print(f"{'='*60}")
    print(f"  {'Txn':<4} {'Scenario':<38} {'P(fraud)':>9} {'Risk':<7} {'Fraud?':<8}")
    print(f"  {'─'*70}")
    for r in summary_rows:
        print(f"  {r['Txn']:<4} {r['Scenario']:<38} {r['P(fraud)']:>9} "
              f"{r['Risk']:<7} {r['Fraud?']:<8}")

    flagged = [r for r in summary_rows if "YES" in r["Fraud?"]]
    print(f"\n  Flagged as fraud : {len(flagged)} of {len(test_cases)} transactions")
    for r in flagged:
        print(f"    → Txn {r['Txn']}: {r['Scenario']}")
    print(f"\n  Total inference time : {total_ms:.1f} ms")
    print(f"  Avg per transaction  : {avg_ms:.2f} ms")
    print(f"{'='*60}")
