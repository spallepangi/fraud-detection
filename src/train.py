"""
train.py — Phase 4: Model Training

Pipeline:
  1. Load preprocessed splits from data/processed/
  2. Train Isolation Forest (unsupervised anomaly detector)
  3. Train XGBoost classifier (supervised fraud detector)
  4. Extract and plot feature importance
  5. Evaluate both models on the validation set
  6. Upload all model artifacts to S3

Run:
    python src/train.py
"""

import sys
import time
from pathlib import Path

import boto3
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import BotoCoreError, ClientError
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

PROCESSED_DIR = config.PROCESSED_PATH
MODELS_DIR    = PROJECT_ROOT / "models"
FIGURES_DIR   = PROJECT_ROOT / "notebooks" / "figures"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_style("whitegrid")


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 1 — load_splits
# ─────────────────────────────────────────────────────────────────────────────

def load_splits():
    """
    Load the preprocessed train / val / test CSVs from data/processed/.

    Separates features (X) from the target (y = Class column) for each split.
    Prints shape and fraud rate of each split as a sanity check.

    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test).

    Raises:
        FileNotFoundError: If any split CSV is missing.
    """
    splits = {}
    for name in ["train", "val", "test"]:
        path = PROCESSED_DIR / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run python src/preprocess.py first."
            )
        splits[name] = pd.read_csv(path)

    results = []
    print(f"  {'Split':<8}  {'Rows':>8}  {'Features':>9}  {'Fraud%':>8}")
    print(f"  {'─'*45}")
    for name, df in splits.items():
        y = df["Class"]
        X = df.drop(columns=["Class"])
        fraud_pct = y.mean() * 100
        print(f"  {name:<8}  {len(df):>8,}  {X.shape[1]:>9}  {fraud_pct:>7.4f}%")
        results.extend([X, y])

    X_train, y_train, X_val, y_val, X_test, y_test = results
    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 2 — train_isolation_forest
# ─────────────────────────────────────────────────────────────────────────────

def train_isolation_forest(X_train, X_val, X_test, y_val):
    """
    Train an Isolation Forest on training features (unsupervised — no labels).

    Adds an 'anomaly_score' column to X_train, X_val, and X_test using the
    model's decision_function output. Lower scores = more anomalous.

    Args:
        X_train: Training features DataFrame.
        X_val:   Validation features DataFrame.
        X_test:  Test features DataFrame.
        y_val:   Validation labels (used only to print discriminative check).

    Returns:
        Tuple of (X_train, X_val, X_test, fitted IsolationForest model).
    """
    print("  Fitting Isolation Forest (this may take ~30 seconds) ...")
    t0 = time.time()

    iso = IsolationForest(
        n_estimators=100,
        contamination=0.002,   # ~0.2% — close to real-world fraud rate
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_train)
    elapsed = time.time() - t0
    print(f"  Training time: {elapsed:.1f}s")

    # decision_function: lower score = more anomalous (inverted for intuition)
    for split_df, name in [(X_train, "train"), (X_val, "val"), (X_test, "test")]:
        split_df["anomaly_score"] = iso.decision_function(split_df)

    # Save model
    model_path = MODELS_DIR / "isolation_forest.pkl"
    joblib.dump(iso, model_path)
    print(f"  Model saved to: {model_path}")

    # Discriminability check on validation
    fraud_mask  = y_val.values == 1
    normal_mask = y_val.values == 0
    fraud_mean  = X_val.loc[y_val.index[fraud_mask],  "anomaly_score"].mean()
    normal_mean = X_val.loc[y_val.index[normal_mask], "anomaly_score"].mean()
    print(f"  Anomaly score — fraud mean:  {fraud_mean:.4f}")
    print(f"  Anomaly score — normal mean: {normal_mean:.4f}")
    if fraud_mean < normal_mean:
        print("  ✓ Fraud scores are LOWER than normal — Isolation Forest is discriminative.")
    else:
        print("  ⚠ Fraud scores are not lower — check contamination parameter.")

    return X_train, X_val, X_test, iso


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 3 — train_xgboost
# ─────────────────────────────────────────────────────────────────────────────

def train_xgboost(X_train, y_train, X_val, y_val):
    """
    Train an XGBoost binary classifier with early stopping on validation AUC.

    scale_pos_weight=1 because SMOTE already balanced the training data.
    Early stopping monitors validation AUC and halts after 20 non-improving rounds.

    Args:
        X_train: SMOTE-balanced training features (includes anomaly_score).
        y_train: Training labels.
        X_val:   Validation features (includes anomaly_score).
        y_val:   Validation labels.

    Returns:
        Tuple of (fitted XGBClassifier, validation predicted probabilities array).
    """
    print("  Fitting XGBoost classifier ...")
    t0 = time.time()

    model = XGBClassifier(
        objective="binary:logistic",
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=1,      # SMOTE already balanced — no additional reweighting
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="auc",
        early_stopping_rounds=20,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    elapsed = time.time() - t0
    best_iter = model.best_iteration
    best_auc  = model.best_score

    print(f"  Training time      : {elapsed:.1f}s")
    print(f"  Best iteration     : {best_iter}")
    print(f"  Best val AUC       : {best_auc:.6f}")

    # Validation probabilities (column 1 = P(fraud))
    val_probs = model.predict_proba(X_val)[:, 1]
    val_auc   = roc_auc_score(y_val, val_probs)
    print(f"  Validation AUC-ROC : {val_auc:.6f}")

    model_path = MODELS_DIR / "xgboost_model.pkl"
    joblib.dump(model, model_path)
    print(f"  Model saved to     : {model_path}")

    return model, val_probs


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 4 — get_feature_importance
# ─────────────────────────────────────────────────────────────────────────────

def get_feature_importance(model, feature_names: list) -> pd.DataFrame:
    """
    Extract XGBoost feature importance by 'gain' and plot the top 15 features.

    Gain measures the average improvement in the loss function brought by each
    feature when it is used in a tree split — the most informative importance
    metric for understanding which features drive predictions.

    Args:
        model:         Fitted XGBClassifier.
        feature_names: List of feature column names.

    Returns:
        DataFrame with columns ['feature', 'importance'] sorted descending.
    """
    raw_scores = model.get_booster().get_score(importance_type="gain")

    importance_df = (
        pd.DataFrame(
            [(feat, raw_scores.get(feat, 0.0)) for feat in feature_names],
            columns=["feature", "importance"],
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    print(f"\n  {'Rank':<5} {'Feature':<15} {'Gain':>10}")
    print(f"  {'─'*35}")
    for i, row in importance_df.head(15).iterrows():
        print(f"  {i+1:<5} {row['feature']:<15} {row['importance']:>10.2f}")

    # Plot
    top15 = importance_df.head(15)
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(top15)))
    ax.barh(top15["feature"][::-1], top15["importance"][::-1],
            color=colors, edgecolor="black", linewidth=0.5)
    ax.set_title("XGBoost Feature Importance (Gain) — Top 15",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Gain")
    plt.tight_layout()
    save_path = FIGURES_DIR / "feature_importance.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure saved to: {save_path}")

    return importance_df


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 5 — evaluate_on_validation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_on_validation(model, X_val, y_val, val_probs=None):
    """
    Compute AUC-ROC and Average Precision on the validation set.
    Plot ROC curve and Precision-Recall curve side by side.

    Args:
        model:     Fitted XGBClassifier.
        X_val:     Validation features.
        y_val:     Validation labels.
        val_probs: Pre-computed probabilities (avoids recomputing).

    Returns:
        Tuple of (roc_auc, avg_precision).
    """
    if val_probs is None:
        val_probs = model.predict_proba(X_val)[:, 1]

    auc_roc   = roc_auc_score(y_val, val_probs)
    avg_prec  = average_precision_score(y_val, val_probs)
    baseline  = y_val.mean()  # fraud rate = AP of a random classifier

    print(f"  Validation AUC-ROC           : {auc_roc:.6f}")
    print(f"  Validation Average Precision : {avg_prec:.6f}")
    print(f"  Baseline AP (random)         : {baseline:.6f}")
    print(f"  AP lift over random          : {avg_prec / baseline:.1f}×")

    # ── ROC curve ─────────────────────────────────────────────────────────────
    fpr, tpr, _ = roc_curve(y_val, val_probs)

    # ── PR curve ──────────────────────────────────────────────────────────────
    precision, recall, _ = precision_recall_curve(y_val, val_probs)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Validation Set — Model Evaluation Curves", fontsize=13, fontweight="bold")

    # ROC
    axes[0].plot(fpr, tpr, color="#e74c3c", linewidth=2,
                 label=f"XGBoost (AUC = {auc_roc:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, label="Random classifier")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].set_title("ROC Curve")
    axes[0].legend()

    # PR curve
    axes[1].plot(recall, precision, color="#3498db", linewidth=2,
                 label=f"XGBoost (AP = {avg_prec:.4f})")
    axes[1].axhline(baseline, color="grey", linestyle="--", linewidth=1,
                    label=f"Random baseline (AP = {baseline:.4f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend()

    plt.tight_layout()
    save_path = FIGURES_DIR / "validation_curves.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure saved to: {save_path}")

    return auc_roc, avg_prec


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 6 — upload_models_to_s3
# ─────────────────────────────────────────────────────────────────────────────

def upload_models_to_s3(bucket: str) -> None:
    """
    Upload all three model artifacts to S3 as a versioned bundle.

    Uploads:
        models/xgboost_model.pkl    → s3://<bucket>/models/xgboost_model.pkl
        models/isolation_forest.pkl → s3://<bucket>/models/isolation_forest.pkl
        models/scaler.pkl           → s3://<bucket>/models/scaler.pkl

    All three must be deployed together — a mismatch between any two will
    produce silently wrong predictions with no error thrown.

    Args:
        bucket: S3 bucket name from config.
    """
    s3 = boto3.client("s3", region_name=config.AWS_REGION)

    uploads = [
        (MODELS_DIR / "xgboost_model.pkl",    "models/xgboost_model.pkl"),
        (MODELS_DIR / "isolation_forest.pkl",  "models/isolation_forest.pkl"),
        (MODELS_DIR / "scaler.pkl",            "models/scaler.pkl"),
    ]

    for local_path, s3_key in uploads:
        file_size = local_path.stat().st_size
        uploaded  = {"bytes": 0}

        def _progress(n, _size=file_size, _name=local_path.name, _up=uploaded):
            _up["bytes"] += n
            pct = _up["bytes"] / _size * 100
            print(f"\r    {_name}: {_up['bytes']/1024**2:.1f}/{_size/1024**2:.1f} MB  ({pct:.0f}%)",
                  end="", flush=True)

        try:
            s3.upload_file(str(local_path), bucket, s3_key, Callback=_progress)
            print()

            resp    = s3.head_object(Bucket=bucket, Key=s3_key)
            s3_size = resp["ContentLength"] / 1024**2
            print(f"    ✓  s3://{bucket}/{s3_key}  ({s3_size:.2f} MB confirmed)")

        except S3UploadFailedError as e:
            print(f"\n  Upload failed for {local_path.name}: {e}")
            if "AccessDenied" in str(e):
                print("  Check IAM: s3:PutObject required.")
            sys.exit(1)

        except ClientError as e:
            print(f"\n  AWS ClientError: {e.response['Error']['Message']}")
            sys.exit(1)

        except BotoCoreError as e:
            print(f"\n  AWS connection error: {e}")
            sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN BLOCK
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pipeline_start = time.time()
    total_steps = 6

    def step(n: int, label: str):
        print(f"\n{'='*60}")
        print(f"  STEP {n} of {total_steps} — {label}")
        print(f"{'='*60}")

    # ── Step 1 ────────────────────────────────────────────────────────────────
    step(1, "Loading preprocessed splits")
    X_train, X_val, X_test, y_train, y_val, y_test = load_splits()

    # ── Step 2 ────────────────────────────────────────────────────────────────
    step(2, "Training Isolation Forest (unsupervised)")
    X_train, X_val, X_test, iso_model = train_isolation_forest(
        X_train, X_val, X_test, y_val
    )

    # ── Step 3 ────────────────────────────────────────────────────────────────
    step(3, "Training XGBoost classifier (supervised)")
    xgb_model, val_probs = train_xgboost(X_train, y_train, X_val, y_val)

    # ── Step 4 ────────────────────────────────────────────────────────────────
    step(4, "Extracting feature importance")
    importance_df = get_feature_importance(xgb_model, X_train.columns.tolist())

    # ── Step 5 ────────────────────────────────────────────────────────────────
    step(5, "Evaluating on validation set")
    auc_roc, avg_prec = evaluate_on_validation(xgb_model, X_val, y_val, val_probs)

    # ── Step 6 ────────────────────────────────────────────────────────────────
    step(6, "Uploading model artifacts to S3")
    upload_models_to_s3(config.S3_BUCKET)

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - pipeline_start
    top3    = importance_df.head(3)["feature"].tolist()

    print(f"\n{'='*60}")
    print(f"  PHASE 4 COMPLETE  —  total runtime: {elapsed:.1f}s")
    print(f"{'='*60}")
    print(f"  Best XGBoost iteration    : {xgb_model.best_iteration}")
    print(f"  Best validation AUC       : {xgb_model.best_score:.6f}")
    print(f"  Validation Avg Precision  : {avg_prec:.6f}")
    print(f"  Top 3 features (gain)     : {', '.join(top3)}")
    print(f"\n  Model artifacts in S3:")
    for key in ["models/xgboost_model.pkl",
                "models/isolation_forest.pkl",
                "models/scaler.pkl"]:
        print(f"    s3://{config.S3_BUCKET}/{key}")
    print(f"\n  Phase 4 complete — ready for evaluation (Phase 5).")
    print(f"{'='*60}")
