"""
evaluate.py — Phase 5: Model Evaluation and Threshold Tuning

Pipeline:
  1. Load all model artifacts and preprocessed splits
  2. Generate fraud probabilities for val and test sets
  3. Find the optimal classification threshold on validation data
  4. Evaluate full metrics at chosen thresholds
  5. Plot ROC and Precision-Recall curves (val vs test)
  6. Analyse the patterns in prediction errors
  7. Save results JSON, update config.py, upload to S3

Run:
    python src/evaluate.py
"""

import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import BotoCoreError, ClientError
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

MODELS_DIR    = PROJECT_ROOT / "models"
PROCESSED_DIR = config.PROCESSED_PATH
FIGURES_DIR   = PROJECT_ROOT / "notebooks" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_style("whitegrid")


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 1 — load_artifacts
# ─────────────────────────────────────────────────────────────────────────────

def load_artifacts():
    """
    Load all three model artifacts and both evaluation splits from disk.

    Regenerates anomaly scores using the same IsolationForest that produced
    them during training — the scores must be computed identically.

    Returns:
        Tuple of (xgb_model, iso_model, scaler,
                  X_val, y_val, X_test, y_test).
    """
    # ── Load models ───────────────────────────────────────────────────────────
    artifacts = {
        "XGBoost model":      MODELS_DIR / "xgboost_model.pkl",
        "Isolation Forest":   MODELS_DIR / "isolation_forest.pkl",
        "StandardScaler":     MODELS_DIR / "scaler.pkl",
    }
    loaded = {}
    for name, path in artifacts.items():
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run src/train.py first.")
        obj = joblib.load(path)
        loaded[name] = obj
        print(f"  ✓  {name:<22} — {type(obj).__name__}")

    xgb_model = loaded["XGBoost model"]
    iso_model  = loaded["Isolation Forest"]
    scaler     = loaded["StandardScaler"]

    # ── Load splits ───────────────────────────────────────────────────────────
    splits = {}
    for name in ["val", "test"]:
        path = PROCESSED_DIR / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run src/preprocess.py first.")
        df = pd.read_csv(path)
        splits[name] = (df.drop(columns=["Class"]), df["Class"])

    X_val,  y_val  = splits["val"]
    X_test, y_test = splits["test"]

    # ── Regenerate anomaly scores (must match training exactly) ──────────────
    X_val["anomaly_score"]  = iso_model.decision_function(X_val)
    X_test["anomaly_score"] = iso_model.decision_function(X_test)

    print(f"\n  Val  shape : {X_val.shape}  |  fraud: {y_val.sum()} ({y_val.mean()*100:.4f}%)")
    print(f"  Test shape : {X_test.shape}  |  fraud: {y_test.sum()} ({y_test.mean()*100:.4f}%)")

    return xgb_model, iso_model, scaler, X_val, y_val, X_test, y_test


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 2 — generate_probabilities
# ─────────────────────────────────────────────────────────────────────────────

def generate_probabilities(model, X_val, X_test, y_val):
    """
    Generate fraud probability scores for validation and test sets.

    Plots overlapping probability distributions for fraud vs. normal on the
    validation set to visualise model confidence and class separation.

    Args:
        model:  Fitted XGBClassifier.
        X_val:  Validation features (with anomaly_score).
        X_test: Test features (with anomaly_score).
        y_val:  Validation labels (used for distribution plot only).

    Returns:
        Tuple of (val_probs, test_probs) as numpy arrays.
    """
    val_probs  = model.predict_proba(X_val)[:, 1]
    test_probs = model.predict_proba(X_test)[:, 1]

    for name, probs in [("Val", val_probs), ("Test", test_probs)]:
        print(f"  {name} probs — min: {probs.min():.4f}  max: {probs.max():.4f}  "
              f"mean: {probs.mean():.4f}  median: {np.median(probs):.4f}")

    # ── Probability distribution plot ─────────────────────────────────────────
    fraud_probs  = val_probs[y_val.values == 1]
    normal_probs = val_probs[y_val.values == 0]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.hist(normal_probs, bins=60, alpha=0.6, color="#2ecc71", label="Normal (Class 0)",
            density=True)
    ax.hist(fraud_probs,  bins=30, alpha=0.8, color="#e74c3c", label="Fraud (Class 1)",
            density=True)
    ax.set_xlabel("Predicted Fraud Probability")
    ax.set_ylabel("Density")
    ax.set_title("Predicted Probability Distributions — Validation Set\n"
                 "(well-separated = strong model signal)", fontweight="bold")
    ax.legend()
    ax.set_xlim(0, 1)
    plt.tight_layout()
    save_path = FIGURES_DIR / "probability_distributions.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure saved: {save_path}")

    return val_probs, test_probs


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 3 — find_optimal_threshold
# ─────────────────────────────────────────────────────────────────────────────

def find_optimal_threshold(y_val, val_probs):
    """
    Sweep thresholds from 0.01 to 0.99 and compute Precision, Recall, F1.

    Identifies:
      - threshold_f1:           maximises F1 score
      - threshold_high_recall:  achieves ≥ 0.90 recall while maximising precision

    Args:
        y_val:     Validation labels.
        val_probs: Validation predicted probabilities.

    Returns:
        Tuple of (threshold_f1, threshold_high_recall, results_df).
    """
    thresholds = np.arange(0.01, 1.00, 0.01)
    rows = []
    for t in thresholds:
        preds = (val_probs >= t).astype(int)
        p = precision_score(y_val, preds, zero_division=0)
        r = recall_score(y_val, preds, zero_division=0)
        f = f1_score(y_val, preds, zero_division=0)
        rows.append({"threshold": round(t, 2), "precision": p, "recall": r, "f1": f})

    results_df = pd.DataFrame(rows)

    # Best F1
    best_f1_row   = results_df.loc[results_df["f1"].idxmax()]
    threshold_f1  = best_f1_row["threshold"]

    # Highest precision with recall >= 0.90
    high_recall   = results_df[results_df["recall"] >= 0.90]
    if high_recall.empty:
        print("  WARNING: No threshold achieves recall ≥ 0.90. Using best-F1 threshold.")
        threshold_high_recall = threshold_f1
    else:
        best_hr_row           = high_recall.loc[high_recall["precision"].idxmax()]
        threshold_high_recall = best_hr_row["threshold"]

    print(f"\n  ┌─────────────────────────────────────────────────────┐")
    print(f"  │  Optimal threshold (max F1)      : {threshold_f1:.2f}                │")
    r = results_df[results_df["threshold"] == threshold_f1].iloc[0]
    print(f"  │    Precision: {r['precision']:.4f}  Recall: {r['recall']:.4f}  F1: {r['f1']:.4f}    │")
    print(f"  │                                                     │")
    print(f"  │  High-recall threshold (≥0.90 R) : {threshold_high_recall:.2f}                │")
    r2 = results_df[results_df["threshold"] == threshold_high_recall].iloc[0]
    print(f"  │    Precision: {r2['precision']:.4f}  Recall: {r2['recall']:.4f}  F1: {r2['f1']:.4f}    │")
    print(f"  └─────────────────────────────────────────────────────┘")

    # ── Plot 1: P / R / F1 vs threshold ──────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Threshold Optimisation Analysis — Validation Set",
                 fontsize=13, fontweight="bold")

    axes[0].plot(results_df["threshold"], results_df["precision"],
                 color="#3498db", linewidth=2, label="Precision")
    axes[0].plot(results_df["threshold"], results_df["recall"],
                 color="#e74c3c", linewidth=2, label="Recall")
    axes[0].plot(results_df["threshold"], results_df["f1"],
                 color="#2ecc71", linewidth=2, label="F1")
    axes[0].axvline(threshold_f1,          color="#2ecc71", linestyle="--",
                    linewidth=1.5, label=f"Best F1 ({threshold_f1:.2f})")
    axes[0].axvline(threshold_high_recall, color="#e74c3c", linestyle="--",
                    linewidth=1.5, label=f"High Recall ({threshold_high_recall:.2f})")
    axes[0].set_xlabel("Threshold")
    axes[0].set_ylabel("Score")
    axes[0].set_title("Precision / Recall / F1 vs Threshold")
    axes[0].legend(fontsize=8)

    # ── Plot 2: P-R tradeoff with threshold markers ───────────────────────────
    axes[1].plot(results_df["recall"], results_df["precision"],
                 color="#9b59b6", linewidth=2)
    f1_row = results_df[results_df["threshold"] == threshold_f1].iloc[0]
    hr_row = results_df[results_df["threshold"] == threshold_high_recall].iloc[0]
    axes[1].scatter([f1_row["recall"]], [f1_row["precision"]],
                    color="#2ecc71", s=100, zorder=5,
                    label=f"Best F1 (t={threshold_f1:.2f})")
    axes[1].scatter([hr_row["recall"]], [hr_row["precision"]],
                    color="#e74c3c", s=100, zorder=5,
                    label=f"High Recall (t={threshold_high_recall:.2f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Tradeoff")
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    save_path = FIGURES_DIR / "threshold_analysis.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure saved: {save_path}")

    return threshold_f1, threshold_high_recall, results_df


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 4 — evaluate_at_threshold
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_at_threshold(y_true, probs, threshold: float, split_name: str) -> dict:
    """
    Compute a full suite of classification metrics at a given threshold.

    Prints every metric with a plain-English fraud-detection interpretation.
    Saves a confusion matrix heatmap to notebooks/figures/.

    Args:
        y_true:     True labels.
        probs:      Predicted fraud probabilities.
        threshold:  Classification threshold.
        split_name: Label for output filenames ('val', 'test', etc.).

    Returns:
        Dict of all computed metrics.
    """
    preds = (probs >= threshold).astype(int)
    cm    = confusion_matrix(y_true, preds)
    tn, fp, fn, tp = cm.ravel()

    auc_roc  = roc_auc_score(y_true, probs)
    avg_prec = average_precision_score(y_true, probs)
    prec     = precision_score(y_true, preds, zero_division=0)
    rec      = recall_score(y_true, preds, zero_division=0)
    f1       = f1_score(y_true, preds, zero_division=0)
    acc      = (tp + tn) / len(y_true)
    fpr_val  = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr_val  = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    print(f"\n  ── {split_name.upper()} SET  (threshold = {threshold:.4f}) ──")
    print(f"  {'Metric':<28} {'Value':>10}  Plain-English Meaning")
    print(f"  {'─'*75}")
    rows = [
        ("Precision",            f"{prec:.4f}",   f"Of {tp+fp} flagged, {tp} are real fraud ({prec*100:.1f}% hit rate)"),
        ("Recall (Sensitivity)", f"{rec:.4f}",    f"Caught {tp} of {tp+fn} real frauds ({rec*100:.1f}% detected)"),
        ("F1 Score",             f"{f1:.4f}",     "Harmonic mean of Precision and Recall"),
        ("ROC-AUC",              f"{auc_roc:.4f}","Ranking quality: 1.0 = perfect, 0.5 = random"),
        ("Average Precision",    f"{avg_prec:.4f}","Area under PR curve — sensitive to imbalance"),
        ("Accuracy",             f"{acc:.4f}",    f"Misleading on imbalanced data ({acc*100:.2f}% correct)"),
        ("False Positive Rate",  f"{fpr_val:.4f}",f"{fp} legit txns blocked ({fpr_val*100:.2f}% of normal)"),
        ("False Negative Rate",  f"{fnr_val:.4f}",f"{fn} frauds missed — customer lost money ({fnr_val*100:.1f}% of fraud)"),
        ("True Positives",       str(tp),         "Fraud correctly flagged ✓"),
        ("False Positives",      str(fp),         "Legit transactions wrongly blocked ✗"),
        ("True Negatives",       str(tn),         "Legit transactions correctly cleared ✓"),
        ("False Negatives",      str(fn),         "Fraud transactions missed ✗ (worst outcome)"),
    ]
    for label, val, meaning in rows:
        print(f"  {label:<28} {val:>10}  {meaning}")

    # ── Confusion matrix plot ─────────────────────────────────────────────────
    pct = cm / cm.sum() * 100
    labels = np.array([
        [f"{tn}\n({pct[0,0]:.2f}%)", f"{fp}\n({pct[0,1]:.2f}%)"],
        [f"{fn}\n({pct[1,0]:.2f}%)", f"{tp}\n({pct[1,1]:.2f}%)"],
    ])
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", ax=ax,
                xticklabels=["Predicted Normal", "Predicted Fraud"],
                yticklabels=["Actual Normal",    "Actual Fraud"],
                linewidths=0.5, cbar=False, annot_kws={"size": 13})
    ax.set_title(f"Confusion Matrix — {split_name.upper()} set  (t={threshold:.4f})",
                 fontweight="bold")
    plt.tight_layout()
    save_path = FIGURES_DIR / f"confusion_matrix_{split_name}.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix saved: {save_path}")

    return dict(precision=prec, recall=rec, f1=f1, roc_auc=auc_roc,
                avg_precision=avg_prec, accuracy=acc, fpr=fpr_val, fnr=fnr_val,
                tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
                threshold=threshold)


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 5 — plot_roc_and_pr_curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc_and_pr_curves(y_val, val_probs, y_test, test_probs):
    """
    Plot ROC and Precision-Recall curves for both val and test on the same axes.

    Warns if test performance is more than 2 pp below validation on either
    AUC or Average Precision (possible overfitting signal).

    Args:
        y_val, val_probs:   Validation labels and probabilities.
        y_test, test_probs: Test labels and probabilities.
    """
    val_auc   = roc_auc_score(y_val,  val_probs)
    test_auc  = roc_auc_score(y_test, test_probs)
    val_ap    = average_precision_score(y_val,  val_probs)
    test_ap   = average_precision_score(y_test, test_probs)
    baseline  = y_test.mean()

    fpr_v, tpr_v, _ = roc_curve(y_val,  val_probs)
    fpr_t, tpr_t, _ = roc_curve(y_test, test_probs)
    prec_v, rec_v, _ = precision_recall_curve(y_val,  val_probs)
    prec_t, rec_t, _ = precision_recall_curve(y_test, test_probs)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("ROC and Precision-Recall Curves: Val vs Test",
                 fontsize=13, fontweight="bold")

    # ROC
    axes[0].plot(fpr_v, tpr_v, color="#3498db", lw=2,
                 label=f"Val  (AUC = {val_auc:.4f})")
    axes[0].plot(fpr_t, tpr_t, color="#e74c3c", lw=2, linestyle="--",
                 label=f"Test (AUC = {test_auc:.4f})")
    axes[0].plot([0,1],[0,1], "k--", lw=1, label="Random baseline")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend()

    # PR
    axes[1].plot(rec_v, prec_v, color="#3498db", lw=2,
                 label=f"Val  (AP = {val_ap:.4f})")
    axes[1].plot(rec_t, prec_t, color="#e74c3c", lw=2, linestyle="--",
                 label=f"Test (AP = {test_ap:.4f})")
    axes[1].axhline(baseline, color="grey", linestyle=":", lw=1.5,
                    label=f"Random baseline (AP = {baseline:.4f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend()

    plt.tight_layout()
    save_path = FIGURES_DIR / "roc_pr_curves.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure saved: {save_path}")

    # Generalisation gap check
    auc_gap = val_auc - test_auc
    ap_gap  = val_ap  - test_ap
    print(f"\n  Generalisation gap — AUC: {auc_gap:+.4f}  |  AP: {ap_gap:+.4f}")
    if auc_gap > 0.02:
        print("  ⚠  WARNING: Test AUC is >2pp below val — possible overfitting.")
    if ap_gap > 0.02:
        print("  ⚠  WARNING: Test AP is >2pp below val — possible overfitting.")
    if auc_gap <= 0.02 and ap_gap <= 0.02:
        print("  ✓  Test performance is within 2pp of validation — good generalisation.")


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 6 — analyze_errors
# ─────────────────────────────────────────────────────────────────────────────

def analyze_errors(X_test, y_test, test_probs, threshold: float):
    """
    Decompose prediction errors into False Negatives and False Positives.

    Analyses whether missed frauds (FN) or wrongly blocked legit transactions
    (FP) share distinguishing characteristics in Amount or anomaly_score.

    Args:
        X_test:    Test features DataFrame (includes anomaly_score).
        y_test:    Test labels.
        test_probs: Predicted probabilities on test set.
        threshold:  Classification threshold.
    """
    preds   = (test_probs >= threshold).astype(int)
    y_arr   = y_test.values
    X_reset = X_test.reset_index(drop=True)

    fn_mask = (preds == 0) & (y_arr == 1)   # fraud we missed
    fp_mask = (preds == 1) & (y_arr == 0)   # legit we wrongly blocked
    tp_mask = (preds == 1) & (y_arr == 1)   # fraud we correctly caught
    tn_mask = (preds == 0) & (y_arr == 0)   # legit we correctly cleared

    fn_df = X_reset[fn_mask]
    fp_df = X_reset[fp_mask]
    tp_df = X_reset[tp_mask]
    tn_df = X_reset[tn_mask]

    print(f"\n  Error breakdown:")
    print(f"  {'─'*55}")
    print(f"  False Negatives (fraud missed)  : {fn_mask.sum():>5,}")
    print(f"  False Positives (legit blocked) : {fp_mask.sum():>5,}")
    print(f"  True Positives  (fraud caught)  : {tp_mask.sum():>5,}")
    print(f"  True Negatives  (legit cleared) : {tn_mask.sum():>5,}")

    if len(fn_df) > 0 and len(tp_df) > 0:
        print(f"\n  Missed fraud (FN) vs Caught fraud (TP) — Amount:")
        print(f"    Mean Amount — False Negatives : €{fn_df['Amount'].mean():>8.2f}")
        print(f"    Mean Amount — True Positives  : €{tp_df['Amount'].mean():>8.2f}")
        print(f"    Mean anomaly_score — FN       : {fn_df['anomaly_score'].mean():>8.4f}")
        print(f"    Mean anomaly_score — TP       : {tp_df['anomaly_score'].mean():>8.4f}")

    if len(fp_df) > 0 and len(tn_df) > 0:
        print(f"\n  Wrongly blocked (FP) vs Correctly cleared (TN) — Amount:")
        print(f"    Mean Amount — False Positives : €{fp_df['Amount'].mean():>8.2f}")
        print(f"    Mean Amount — True Negatives  : €{tn_df['Amount'].mean():>8.2f}")

    # ── Error distribution plots ──────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Error Analysis — Amount Distributions", fontsize=13, fontweight="bold")

    if len(fn_df) > 0:
        axes[0].hist(fn_df["Amount"], bins=20, color="#e74c3c", alpha=0.8,
                     label=f"False Negatives (n={len(fn_df)})", density=True)
    if len(tp_df) > 0:
        axes[0].hist(tp_df["Amount"], bins=20, color="#2ecc71", alpha=0.6,
                     label=f"True Positives  (n={len(tp_df)})", density=True)
    axes[0].set_xlabel("Amount (scaled)")
    axes[0].set_title("Fraud: Missed (FN) vs Caught (TP)")
    axes[0].legend(fontsize=9)

    if len(fp_df) > 0:
        axes[1].hist(fp_df["Amount"], bins=20, color="#e67e22", alpha=0.8,
                     label=f"False Positives (n={len(fp_df)})", density=True)
    if len(tn_df) > 0:
        axes[1].hist(tn_df["Amount"], bins=20, color="#3498db", alpha=0.5,
                     label=f"True Negatives  (n={len(tn_df)})", density=True)
    axes[1].set_xlabel("Amount (scaled)")
    axes[1].set_title("Legit: Wrongly Blocked (FP) vs Cleared (TN)")
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    save_path = FIGURES_DIR / "error_analysis.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure saved: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 7 — save_results
# ─────────────────────────────────────────────────────────────────────────────

def save_results(metrics_val: dict, metrics_test: dict,
                 threshold_f1: float, threshold_high_recall: float,
                 bucket: str) -> None:
    """
    Persist evaluation results to JSON, update config.py, and upload to S3.

    The threshold is treated as a versioned hyperparameter of the deployed
    system and must be saved alongside the model weights.

    Args:
        metrics_val:            Metrics dict from evaluate_at_threshold (val).
        metrics_test:           Metrics dict from evaluate_at_threshold (test).
        threshold_f1:           Optimal F1 threshold.
        threshold_high_recall:  High-recall threshold.
        bucket:                 S3 bucket name.
    """
    results = {
        "model_version":          "v1",
        "evaluation_timestamp":   datetime.now(timezone.utc).isoformat(),
        "threshold_f1":           round(float(threshold_f1), 4),
        "threshold_high_recall":  round(float(threshold_high_recall), 4),
        "validation_metrics":     {k: round(float(v), 6) if isinstance(v, float) else v
                                   for k, v in metrics_val.items()},
        "test_metrics":           {k: round(float(v), 6) if isinstance(v, float) else v
                                   for k, v in metrics_test.items()},
    }

    # Save JSON
    json_path = MODELS_DIR / "evaluation_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved: {json_path}")

    # Update FRAUD_THRESHOLD in config.py
    config_path = PROJECT_ROOT / "config.py"
    config_text = config_path.read_text()
    new_value   = round(float(threshold_f1), 4)
    updated     = re.sub(
        r"(FRAUD_THRESHOLD\s*=\s*)[\d.]+",
        f"\\g<1>{new_value}",
        config_text,
    )
    config_path.write_text(updated)
    # Confirm the change
    for line in updated.splitlines():
        if "FRAUD_THRESHOLD" in line:
            print(f"  config.py updated → {line.strip()}")
            break

    # Upload to S3
    s3 = boto3.client("s3", region_name=config.AWS_REGION)
    s3_key = "models/evaluation_results.json"
    try:
        s3.upload_file(str(json_path), bucket, s3_key)
        s3.head_object(Bucket=bucket, Key=s3_key)
        print(f"  ✓ Uploaded: s3://{bucket}/{s3_key}")
    except (S3UploadFailedError, ClientError, BotoCoreError) as e:
        print(f"  S3 upload failed: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN BLOCK
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pipeline_start = time.time()
    total_steps    = 9

    def step(n: int, label: str):
        print(f"\n{'='*60}")
        print(f"  STEP {n} of {total_steps} — {label}")
        print(f"{'='*60}")

    # ── Step 1 ────────────────────────────────────────────────────────────────
    step(1, "Loading artifacts and splits")
    xgb_model, iso_model, scaler, X_val, y_val, X_test, y_test = load_artifacts()

    # ── Step 2 ────────────────────────────────────────────────────────────────
    step(2, "Generating fraud probabilities")
    val_probs, test_probs = generate_probabilities(xgb_model, X_val, X_test, y_val)

    # ── Step 3 ────────────────────────────────────────────────────────────────
    step(3, "Finding optimal threshold on validation set")
    threshold_f1, threshold_high_recall, threshold_df = find_optimal_threshold(
        y_val, val_probs
    )

    # ── Step 4 ────────────────────────────────────────────────────────────────
    step(4, "Full evaluation — Validation set at optimal F1 threshold")
    metrics_val = evaluate_at_threshold(y_val, val_probs, threshold_f1, "val")

    # ── Step 5 ────────────────────────────────────────────────────────────────
    step(5, "Full evaluation — Test set at optimal F1 threshold")
    metrics_test = evaluate_at_threshold(y_test, test_probs, threshold_f1, "test")

    # ── Step 6 ────────────────────────────────────────────────────────────────
    step(6, "Full evaluation — Test set at high-recall threshold")
    metrics_test_hr = evaluate_at_threshold(
        y_test, test_probs, threshold_high_recall, "test_high_recall"
    )

    # ── Step 7 ────────────────────────────────────────────────────────────────
    step(7, "Plotting ROC and PR curves (val vs test)")
    plot_roc_and_pr_curves(y_val, val_probs, y_test, test_probs)

    # ── Step 8 ────────────────────────────────────────────────────────────────
    step(8, "Error analysis on test set")
    analyze_errors(X_test, y_test, test_probs, threshold_f1)

    # ── Step 9 ────────────────────────────────────────────────────────────────
    step(9, "Saving results and uploading to S3")
    save_results(metrics_val, metrics_test, threshold_f1,
                 threshold_high_recall, config.S3_BUCKET)

    # ── Final summary ─────────────────────────────────────────────────────────
    elapsed = time.time() - pipeline_start
    print(f"\n{'='*60}")
    print(f"  PHASE 5 COMPLETE  —  runtime: {elapsed:.1f}s")
    print(f"{'='*60}")
    print(f"  {'Metric':<28} {'Validation':>12} {'Test':>12}")
    print(f"  {'─'*54}")
    for key, label in [("precision","Precision"), ("recall","Recall"),
                       ("f1","F1 Score"), ("roc_auc","ROC-AUC"),
                       ("avg_precision","Avg Precision")]:
        v = metrics_val.get(key, 0)
        t = metrics_test.get(key, 0)
        print(f"  {label:<28} {v:>12.4f} {t:>12.4f}")
    print(f"\n  Optimal threshold (F1)      : {threshold_f1:.4f}")
    print(f"  High-recall threshold       : {threshold_high_recall:.4f}")
    print(f"{'='*60}")
