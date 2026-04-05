"""
preprocess.py — Phase 3: Feature Engineering and Data Preprocessing

Pipeline:
  1. Load raw creditcard.csv
  2. Data quality checks and cleaning
  3. Scale Amount and Time with StandardScaler
  4. Stratified train / val / test split (70 / 15 / 15)
  5. Apply SMOTE to training data only
  6. Save splits to data/processed/
  7. Upload splits and scaler to S3

Run:
    python src/preprocess.py
"""

import sys
import time
from pathlib import Path

import boto3
import joblib
import numpy as np
import pandas as pd
from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import BotoCoreError, ClientError
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ── Project root on sys.path so we can import config ─────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

MODELS_DIR    = PROJECT_ROOT / "models"
PROCESSED_DIR = config.PROCESSED_PATH   # data/processed/


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 1 — load_data
# ─────────────────────────────────────────────────────────────────────────────

def load_data(path: Path) -> pd.DataFrame:
    """
    Load creditcard.csv from disk into a pandas DataFrame.

    Args:
        path: Full path to creditcard.csv.

    Returns:
        DataFrame with all 31 columns intact.

    Raises:
        FileNotFoundError: If the CSV does not exist at the given path.
        ValueError:        If the Class column is missing.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path}\n"
            "Run Phase 1 (src/ingest.py) first to download the data."
        )

    df = pd.read_csv(path)

    if "Class" not in df.columns:
        raise ValueError(
            "Class column is missing. This does not look like the creditcard.csv file."
        )

    print(f"  Loaded  : {path.name}")
    print(f"  Shape   : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Memory  : {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 2 — check_data_quality
# ─────────────────────────────────────────────────────────────────────────────

def check_data_quality(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run data quality checks and return a cleaned DataFrame.

    Checks:
      - No null values in any column
      - No duplicate rows (warns and drops if found)
      - Class column contains only 0 and 1
      - Amount column has no negative values

    Args:
        df: Raw DataFrame from load_data.

    Returns:
        Cleaned DataFrame with duplicates removed.

    Raises:
        ValueError: On null values, invalid Class values, or negative Amounts.
    """
    # ── Null check ────────────────────────────────────────────────────────────
    null_counts = df.isnull().sum()
    if null_counts.sum() > 0:
        bad_cols = null_counts[null_counts > 0].to_dict()
        raise ValueError(
            f"Null values found — cannot proceed.\n"
            f"Affected columns: {bad_cols}\n"
            "Investigate the source data before rerunning."
        )

    # ── Duplicate check ───────────────────────────────────────────────────────
    dupe_count = df.duplicated().sum()
    if dupe_count > 0:
        print(f"  WARNING : {dupe_count:,} duplicate rows found — dropping them.")
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"  Rows after dedup: {len(df):,}")

    # ── Class values ──────────────────────────────────────────────────────────
    invalid = set(df["Class"].unique()) - {0, 1}
    if invalid:
        raise ValueError(
            f"Class column contains unexpected values: {invalid}. "
            "Expected only 0 (normal) and 1 (fraud)."
        )

    # ── Amount non-negative ───────────────────────────────────────────────────
    neg_amounts = (df["Amount"] < 0).sum()
    if neg_amounts > 0:
        raise ValueError(
            f"Amount column has {neg_amounts:,} negative values. "
            "Transaction amounts should be ≥ 0."
        )

    print(f"  Data quality passed — {len(df):,} clean rows ready.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 3 — scale_features
# ─────────────────────────────────────────────────────────────────────────────

def scale_features(df: pd.DataFrame):
    """
    Fit a StandardScaler on Amount and Time, transform those columns in-place,
    and save the fitted scaler to models/scaler.pkl.

    V1–V28 are NOT scaled — they are already standardised by the bank's PCA.

    Args:
        df: Cleaned DataFrame from check_data_quality.

    Returns:
        Tuple of (scaled DataFrame, fitted StandardScaler).
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    scaler_path = MODELS_DIR / "scaler.pkl"

    cols_to_scale = ["Amount", "Time"]
    scaler = StandardScaler()

    # Fit only on these two columns, then transform
    df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])

    # Persist the fitted scaler
    joblib.dump(scaler, scaler_path)

    # Report what the scaler learned
    for i, col in enumerate(cols_to_scale):
        print(f"  {col:<8} — mean: {scaler.mean_[i]:>12.4f}  |  std: {scaler.scale_[i]:>10.4f}")

    print(f"  Scaler saved to: {scaler_path}")
    return df, scaler


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 4 — split_data
# ─────────────────────────────────────────────────────────────────────────────

def split_data(df: pd.DataFrame):
    """
    Perform a stratified 70 / 15 / 15 train / val / test split.

    Stratification ensures every split has approximately the same fraud rate
    as the full dataset (~0.17%), preventing any split from having zero fraud.

    Args:
        df: Scaled, cleaned DataFrame.

    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test).
    """
    X = df.drop(columns=["Class"])
    y = df["Class"]

    # First split: 70% train, 30% temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    # Second split: split the 30% temp evenly into 15% val and 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    def _report(name, y_split):
        fraud = y_split.sum()
        pct   = fraud / len(y_split) * 100
        print(f"  {name:<10}: {len(y_split):>7,} rows | fraud: {int(fraud):>4,} ({pct:.4f}%)")

    print(f"  {'Split':<10}  {'Rows':>7}   {'Fraud count + rate'}")
    print(f"  {'─'*52}")
    _report("Train",      y_train)
    _report("Validation", y_val)
    _report("Test",       y_test)

    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 5 — apply_smote
# ─────────────────────────────────────────────────────────────────────────────

def apply_smote(X_train: pd.DataFrame, y_train: pd.Series):
    """
    Apply SMOTE to the training data only to balance the class distribution.

    SMOTE creates synthetic fraud examples by interpolating between real ones.
    It is applied ONLY to the training set — never to validation or test data.

    Args:
        X_train: Training features (pre-SMOTE).
        y_train: Training labels (pre-SMOTE).

    Returns:
        Tuple of (X_train_resampled, y_train_resampled) as numpy arrays.
    """
    # Before
    before_normal = int((y_train == 0).sum())
    before_fraud  = int((y_train == 1).sum())
    print(f"  Before SMOTE — normal: {before_normal:,}  |  fraud: {before_fraud:,}  "
          f"(ratio {before_normal // before_fraud}:1)")

    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)

    # After
    after_normal = int((y_res == 0).sum())
    after_fraud  = int((y_res == 1).sum())
    print(f"  After SMOTE  — normal: {after_normal:,}  |  fraud: {after_fraud:,}  "
          f"(ratio 1:1 ✓)")
    print(f"  Total training rows after SMOTE: {len(X_res):,}")

    return X_res, y_res


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 6 — save_splits
# ─────────────────────────────────────────────────────────────────────────────

def save_splits(
    X_train_res, y_train_res,
    X_val,   y_val,
    X_test,  y_test,
) -> None:
    """
    Reconstruct full DataFrames for each split and save them as CSV files
    to data/processed/.

    Files saved:
        data/processed/train.csv  — SMOTE-balanced training data
        data/processed/val.csv    — real, imbalanced validation data
        data/processed/test.csv   — real, imbalanced test data

    Args:
        X_train_res: SMOTE-resampled training features (numpy array).
        y_train_res: SMOTE-resampled training labels (numpy array).
        X_val:       Validation features (DataFrame).
        y_val:       Validation labels (Series).
        X_test:      Test features (DataFrame).
        y_test:      Test labels (Series).
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Reconstruct column names for the SMOTE output (comes back as numpy array)
    feature_cols = X_val.columns.tolist()

    splits = {
        "train": (
            pd.DataFrame(X_train_res, columns=feature_cols)
            .assign(Class=y_train_res),
        ),
        "val": (
            X_val.reset_index(drop=True)
            .assign(Class=y_val.reset_index(drop=True)),
        ),
        "test": (
            X_test.reset_index(drop=True)
            .assign(Class=y_test.reset_index(drop=True)),
        ),
    }

    print(f"  {'File':<12}  {'Rows':>8}  {'Size MB':>8}  {'Fraud%':>8}")
    print(f"  {'─'*46}")

    for name, (split_df,) in splits.items():
        path = PROCESSED_DIR / f"{name}.csv"
        split_df.to_csv(path, index=False)
        size_mb     = path.stat().st_size / 1024**2
        fraud_pct   = split_df["Class"].mean() * 100
        fraud_count = int(split_df["Class"].sum())
        print(f"  {name+'.csv':<12}  {len(split_df):>8,}  {size_mb:>7.1f}MB  "
              f"{fraud_pct:>7.4f}%  ({fraud_count:,} fraud)")


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 7 — upload_to_s3
# ─────────────────────────────────────────────────────────────────────────────

def upload_to_s3(bucket: str) -> None:
    """
    Upload processed splits and scaler to S3.

    Uploads:
        data/processed/train.csv  → s3://<bucket>/processed/train.csv
        data/processed/val.csv    → s3://<bucket>/processed/val.csv
        data/processed/test.csv   → s3://<bucket>/processed/test.csv
        models/scaler.pkl         → s3://<bucket>/models/scaler.pkl

    Args:
        bucket: S3 bucket name from config.
    """
    s3 = boto3.client("s3", region_name=config.AWS_REGION)

    uploads = [
        (PROCESSED_DIR / "train.csv",     "processed/train.csv"),
        (PROCESSED_DIR / "val.csv",       "processed/val.csv"),
        (PROCESSED_DIR / "test.csv",      "processed/test.csv"),
        (MODELS_DIR    / "scaler.pkl",    "models/scaler.pkl"),
    ]

    for local_path, s3_key in uploads:
        file_size    = local_path.stat().st_size
        size_mb      = file_size / 1024**2
        uploaded     = {"bytes": 0}

        def _progress(n, _size=file_size, _name=local_path.name, _up=uploaded):
            _up["bytes"] += n
            pct = _up["bytes"] / _size * 100
            print(f"\r    {_name}: {_up['bytes']/1024**2:.1f}/{_size/1024**2:.1f} MB  ({pct:.0f}%)",
                  end="", flush=True)

        try:
            s3.upload_file(str(local_path), bucket, s3_key, Callback=_progress)
            print()  # newline after progress

            # Verify
            resp    = s3.head_object(Bucket=bucket, Key=s3_key)
            s3_size = resp["ContentLength"] / 1024**2
            print(f"    ✓  s3://{bucket}/{s3_key}  ({s3_size:.1f} MB confirmed)")

        except S3UploadFailedError as e:
            print(f"\n  Upload failed for {local_path.name}: {e}")
            if "AccessDenied" in str(e):
                print("  Check IAM permissions: s3:PutObject required.")
            sys.exit(1)

        except ClientError as e:
            code = e.response["Error"]["Code"]
            print(f"\n  AWS error ({code}): {e.response['Error']['Message']}")
            sys.exit(1)

        except BotoCoreError as e:
            print(f"\n  AWS connection error: {e}")
            sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN BLOCK
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    start_time = time.time()
    total_steps = 7

    def step(n: int, label: str):
        print(f"\n{'='*60}")
        print(f"  STEP {n} of {total_steps} — {label}")
        print(f"{'='*60}")

    # ── Step 1: Load ──────────────────────────────────────────────────────────
    step(1, "Loading data")
    df = load_data(config.RAW_DATA_PATH)

    # ── Step 2: Quality checks ────────────────────────────────────────────────
    step(2, "Data quality checks")
    df = check_data_quality(df)

    # ── Step 3: Scale ─────────────────────────────────────────────────────────
    step(3, "Scaling Amount and Time")
    df, scaler = scale_features(df)

    # ── Step 4: Split ─────────────────────────────────────────────────────────
    step(4, "Stratified train / val / test split")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    # ── Step 5: SMOTE ─────────────────────────────────────────────────────────
    step(5, "Applying SMOTE to training data only")
    X_train_res, y_train_res = apply_smote(X_train, y_train)

    # ── Step 6: Save splits ───────────────────────────────────────────────────
    step(6, "Saving splits to data/processed/")
    save_splits(X_train_res, y_train_res, X_val, y_val, X_test, y_test)

    # ── Step 7: Upload to S3 ──────────────────────────────────────────────────
    step(7, "Uploading to S3")
    upload_to_s3(config.S3_BUCKET)

    elapsed = time.time() - start_time

    # ── Completion block ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  PHASE 3 COMPLETE  —  total time: {elapsed:.1f}s")
    print(f"{'='*60}")

    for name in ["train", "val", "test"]:
        path = PROCESSED_DIR / f"{name}.csv"
        tmp  = pd.read_csv(path, usecols=["Class"])
        rows = len(tmp)
        pct  = tmp["Class"].mean() * 100
        print(f"  {name+'.csv':<10}: {rows:>8,} rows  |  fraud rate: {pct:.4f}%")

    print(f"\n  Scaler   : {MODELS_DIR / 'scaler.pkl'}")
    print(f"  S3 URIs  :")
    for key in ["processed/train.csv", "processed/val.csv",
                "processed/test.csv", "models/scaler.pkl"]:
        print(f"    s3://{config.S3_BUCKET}/{key}")
    print(f"{'='*60}")
