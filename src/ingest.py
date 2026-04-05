"""
ingest.py — Phase 1: Data Ingestion Pipeline

Handles the full data ingestion workflow:
  1. Unzip creditcard.csv.zip from the project root
  2. Validate the extracted CSV for schema and data integrity
  3. Upload the validated file to S3
  4. Print a final summary confirming Phase 1 completion

Run directly:
    python src/ingest.py
"""

import sys
import zipfile
from pathlib import Path

import boto3
import pandas as pd
from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import BotoCoreError, ClientError

# ── Add project root to path so we can import config ─────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config

# ── Expected schema ───────────────────────────────────────────────────────────
EXPECTED_COLUMNS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount", "Class"]
)


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Unzip
# ─────────────────────────────────────────────────────────────────────────────

def unzip_data(zip_path: Path, output_dir: Path) -> Path:
    """
    Unzip creditcard.csv.zip into the target output directory.

    Args:
        zip_path:   Full path to the .zip file.
        output_dir: Directory where the CSV will be extracted.

    Returns:
        Path to the extracted creditcard.csv file.

    Raises:
        FileNotFoundError: If the zip file does not exist.
        zipfile.BadZipFile: If the file is not a valid zip archive.
    """
    if not zip_path.exists():
        raise FileNotFoundError(
            f"Zip file not found: {zip_path}\n"
            "Make sure creditcard.csv.zip is in the project root."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "creditcard.csv"

    if csv_path.exists():
        size_mb = csv_path.stat().st_size / (1024 ** 2)
        print(f"[Step 1] creditcard.csv already extracted ({size_mb:.1f} MB) — skipping unzip.")
        return csv_path

    print(f"[Step 1] Unzipping {zip_path.name} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        # Find the CSV inside the archive (may be nested in a subfolder)
        csv_members = [m for m in zf.namelist() if m.endswith(".csv")]
        if not csv_members:
            raise ValueError("No .csv file found inside the zip archive.")

        # Extract just the CSV, flattening any subfolder structure
        source_name = csv_members[0]
        with zf.open(source_name) as src, open(csv_path, "wb") as dst:
            dst.write(src.read())

    size_mb = csv_path.stat().st_size / (1024 ** 2)
    print(f"[Step 1] Extracted: {csv_path}")
    print(f"         File size: {size_mb:.1f} MB")
    return csv_path


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Validate
# ─────────────────────────────────────────────────────────────────────────────

def validate_data(csv_path: Path) -> pd.DataFrame:
    """
    Load and validate the extracted creditcard.csv file.

    Checks performed:
      - Row count is approximately 284,807
      - All expected columns are present
      - Class column contains only 0 and 1
      - No null values exist

    Args:
        csv_path: Path to the creditcard.csv file.

    Returns:
        Validated pandas DataFrame.

    Raises:
        ValueError: If any validation check fails, with a clear description.
    """
    print(f"\n[Step 2] Loading and validating {csv_path.name} ...")
    df = pd.read_csv(csv_path)

    errors = []

    # ── Check row count ───────────────────────────────────────────────────────
    expected_rows = 284_807
    tolerance = 1000  # allow slight variation in case of header differences
    if abs(len(df) - expected_rows) > tolerance:
        errors.append(
            f"Row count mismatch: expected ~{expected_rows:,}, got {len(df):,}. "
            "Check that you are using the correct creditcard.csv file."
        )

    # ── Check columns ─────────────────────────────────────────────────────────
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing columns: {missing_cols}")

    extra_cols = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if extra_cols:
        errors.append(f"Unexpected extra columns: {extra_cols}")

    # ── Check Class values ────────────────────────────────────────────────────
    if "Class" in df.columns:
        invalid_classes = set(df["Class"].unique()) - {0, 1}
        if invalid_classes:
            errors.append(
                f"Class column contains unexpected values: {invalid_classes}. "
                "Expected only 0 (normal) and 1 (fraud)."
            )

    # ── Check for nulls ───────────────────────────────────────────────────────
    null_counts = df.isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0]
    if not cols_with_nulls.empty:
        print(f"[Step 2] WARNING: Null values detected:\n{cols_with_nulls}")

    # ── Raise on errors ───────────────────────────────────────────────────────
    if errors:
        raise ValueError(
            "Data validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
        )

    # ── Print validation summary ──────────────────────────────────────────────
    fraud_cases = int((df["Class"] == 1).sum())
    normal_cases = int((df["Class"] == 0).sum())
    fraud_pct = fraud_cases / len(df) * 100

    print(f"[Step 2] Validation passed.")
    print(f"         Total rows    : {len(df):,}")
    print(f"         Total columns : {len(df.columns)}")
    print(f"         Fraud cases   : {fraud_cases:,}  ({fraud_pct:.4f}%)")
    print(f"         Normal cases  : {normal_cases:,}")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Upload to S3
# ─────────────────────────────────────────────────────────────────────────────

def upload_to_s3(csv_path: Path, bucket: str, s3_key: str, region: str) -> None:
    """
    Upload a local file to S3, showing upload progress, and verify the upload.

    Args:
        csv_path: Local path to the file to upload.
        bucket:   S3 bucket name.
        s3_key:   Destination key inside the bucket (e.g. 'raw/creditcard.csv').
        region:   AWS region the bucket is in.

    Raises:
        SystemExit: On any AWS authentication or permission error.
    """
    file_size = csv_path.stat().st_size
    file_size_mb = file_size / (1024 ** 2)
    uploaded_bytes = {"count": 0}

    def progress_callback(bytes_transferred: int) -> None:
        """Track upload progress and print MB uploaded so far."""
        uploaded_bytes["count"] += bytes_transferred
        uploaded_mb = uploaded_bytes["count"] / (1024 ** 2)
        pct = (uploaded_bytes["count"] / file_size) * 100
        print(
            f"\r[Step 3] Uploading ... {uploaded_mb:.1f} / {file_size_mb:.1f} MB  ({pct:.0f}%)",
            end="",
            flush=True,
        )

    print(f"\n[Step 3] Uploading to s3://{bucket}/{s3_key} ...")

    try:
        s3_client = boto3.client("s3", region_name=region)
        s3_client.upload_file(
            str(csv_path),
            bucket,
            s3_key,
            Callback=progress_callback,
        )
        print()  # newline after progress line

    except ClientError as e:
        code = e.response["Error"]["Code"]
        message = e.response["Error"]["Message"]
        print(f"\n[Step 3] AWS ClientError ({code}): {message}")
        if code == "NoSuchBucket":
            print("         The bucket does not exist. Create it in the AWS console or with:")
            print(f"         aws s3 mb s3://{bucket} --region {region}")
        elif code in ("AccessDenied", "403"):
            print("         Permission denied. Check your IAM user has s3:PutObject on this bucket.")
        sys.exit(1)

    except S3UploadFailedError as e:
        print(f"\n[Step 3] Upload failed: {e}")
        if "AccessDenied" in str(e) or "not authorized" in str(e):
            print("         Your IAM user lacks s3:PutObject permission on this bucket.")
            print(f"         Go to AWS Console → IAM → Users → your user → Add permissions")
            print(f"         Attach policy: AmazonS3FullAccess  (or a scoped s3:PutObject policy)")
        sys.exit(1)

    except BotoCoreError as e:
        print(f"\n[Step 3] AWS connection error: {e}")
        print("         Check that your AWS credentials are configured: aws configure")
        sys.exit(1)

    # ── Verify the upload ─────────────────────────────────────────────────────
    try:
        response = s3_client.head_object(Bucket=bucket, Key=s3_key)
        s3_size_mb = response["ContentLength"] / (1024 ** 2)
        print(f"[Step 3] Upload verified.")
        print(f"         S3 object size: {s3_size_mb:.1f} MB")
        print(f"         S3 URI        : s3://{bucket}/{s3_key}")

    except ClientError as e:
        print(f"[Step 3] Upload verification failed: {e}")
        print("         The file may not have uploaded correctly.")
        sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Summary
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(csv_path: Path, df: pd.DataFrame, bucket: str, s3_key: str) -> None:
    """
    Print a final summary confirming Phase 1 data ingestion is complete.

    Args:
        csv_path: Local path to the CSV file.
        df:       Validated DataFrame.
        bucket:   S3 bucket name.
        s3_key:   S3 key where the file was uploaded.
    """
    fraud_cases = int((df["Class"] == 1).sum())
    fraud_rate = fraud_cases / len(df) * 100

    print("\n" + "=" * 52)
    print("  Phase 1 — Data Ingestion Summary")
    print("=" * 52)
    print(f"  Local file : {csv_path}")
    print(f"  S3 URI     : s3://{bucket}/{s3_key}")
    print(f"  Row count  : {len(df):,}")
    print(f"  Fraud rate : {fraud_rate:.4f}%")
    print("=" * 52)
    print("  Phase 1 data ingestion complete.")
    print("=" * 52)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    zip_path = PROJECT_ROOT.parent / "creditcard.csv.zip"
    s3_key = config.RAW_DATA_PREFIX + "creditcard.csv"

    # Step 1: Unzip
    csv_path = unzip_data(zip_path, config.RAW_DATA_PATH.parent)

    # Step 2: Validate
    df = validate_data(csv_path)

    # Step 3: Upload to S3
    upload_to_s3(csv_path, config.S3_BUCKET, s3_key, config.AWS_REGION)

    # Step 4: Summary
    print_summary(csv_path, df, config.S3_BUCKET, s3_key)
