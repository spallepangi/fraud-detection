"""
create_lambda_layer.py — Phase 7: Build and Publish Lambda Layer

Packages the Python dependencies needed by the fraud-detector Lambda into
an AWS Lambda Layer.  Lambda functions can reference this layer instead of
bundling all dependencies in the deployment zip.

Dependencies installed: numpy, pandas, scikit-learn, xgboost, joblib, scipy

Layer structure (required by Lambda):
    layer.zip
    └── python/
        ├── numpy/
        ├── pandas/
        ├── sklearn/
        ├── xgboost/
        └── ...

How wheels are obtained:
    pip is told to download manylinux2014_x86_64 wheels for Python 3.12.
    This produces Linux-compatible binaries from your Mac without Docker.

Size note:
    The unzipped layer is ~150–250 MB (within Lambda's 250 MB limit).
    If the zip exceeds 50 MB it is uploaded to S3 first and referenced
    by S3 URL — this is the standard approach for large layers.

Run:
    python infrastructure/create_lambda_layer.py

Idempotent: each run publishes a new layer version; existing versions are kept.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import boto3

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

LAYER_NAME = "fraud-detector-dependencies"
LAYER_DESCRIPTION = "numpy, pandas, scikit-learn, xgboost, joblib for fraud-detector"
RUNTIME = "python3.12"

# Packages to include in the layer
PACKAGES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "xgboost",
    "joblib",
    "scipy",
]

# Maximum size for direct Lambda upload; larger files go via S3
MAX_DIRECT_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB


def build_layer_zip(build_dir: Path) -> Path:
    """
    Install dependencies and package them into layer.zip.

    Uses pip's --platform flag to download Linux x86_64 wheels even when
    running on macOS, so the layer is compatible with Lambda's runtime.

    Args:
        build_dir: Temporary directory to work in.

    Returns:
        Path to the created layer.zip file.
    """
    python_dir = build_dir / "python"
    python_dir.mkdir()
    zip_path   = build_dir / "layer.zip"

    print("\n  Installing dependencies for linux/x86_64 ...")
    print(f"  Packages: {', '.join(PACKAGES)}")

    cmd = [
        sys.executable, "-m", "pip", "install",
        *PACKAGES,
        "--target",          str(python_dir),
        "--platform",        "manylinux2014_x86_64",
        "--python-version",  "3.12",
        "--only-binary",     ":all:",
        "--implementation",  "cp",
        "--upgrade",
        "--quiet",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  pip stderr:\n{result.stderr}")
        raise RuntimeError(
            "pip install failed. "
            "Ensure you have pip >= 22 (run: pip install --upgrade pip) "
            "and internet access."
        )

    # Show what was installed
    installed = sorted(p.name for p in python_dir.iterdir() if p.is_dir())
    top_level = [p for p in installed if not p.endswith((".dist-info", ".data"))]
    print(f"  Installed {len(top_level)} top-level packages")

    # ── Strip non-runtime files to stay under Lambda's 262 MB unzipped limit ──
    # Remove: test dirs, __pycache__, *.pyc, .dist-info, .data, source files
    SKIP_DIRS = {
        "__pycache__", "tests", "test",
        "benchmarks", "docs", "_docs",
    }
    SKIP_SUFFIXES = {
        ".pyc", ".pyo", ".pyd.debug",
        ".rst", ".md", ".txt", ".c", ".h", ".pyx",
    }
    SKIP_DIR_SUFFIXES = (".dist-info", ".data")

    # numpy.testing and numpy._core.tests._natype are runtime dependencies
    # used by scipy at import time.  Stripping numpy's test dirs breaks the
    # import chain.  Protect the entire numpy package from directory stripping.
    PROTECTED_TOP_LEVEL = {"numpy"}

    removed = 0
    for item in list(python_dir.rglob("*")):
        if not item.exists():
            continue
        rel = item.relative_to(python_dir)
        # Never strip files from protected packages
        if rel.parts[0] in PROTECTED_TOP_LEVEL:
            continue
        # Skip .dist-info and .data top-level dirs
        if any(part.endswith(SKIP_DIR_SUFFIXES) for part in rel.parts):
            if item.is_file():
                item.unlink()
                removed += 1
            continue
        # Skip test directories and __pycache__
        if any(part in SKIP_DIRS for part in rel.parts):
            if item.is_file():
                item.unlink()
                removed += 1
            continue
        # Skip by suffix
        if item.is_file() and item.suffix in SKIP_SUFFIXES:
            item.unlink()
            removed += 1

    # Remove now-empty directories
    for d in sorted(python_dir.rglob("*"), reverse=True):
        if d.is_dir():
            try:
                d.rmdir()
            except OSError:
                pass  # not empty — keep it

    print(f"  Stripped {removed:,} non-runtime files")

    # Report unzipped size after stripping
    total_bytes = sum(
        f.stat().st_size for f in python_dir.rglob("*") if f.is_file()
    )
    print(f"  Unzipped size after stripping: {total_bytes / 1024 / 1024:.1f} MB")
    if total_bytes > 262_144_000:
        raise RuntimeError(
            f"Unzipped layer is {total_bytes / 1024 / 1024:.0f} MB — "
            "exceeds Lambda's 262 MB limit even after stripping. "
            "Consider splitting into separate layers."
        )

    # ── Zip everything ────────────────────────────────────────────────────────
    print("\n  Creating layer.zip ...")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in python_dir.rglob("*"):
            if file.is_file():
                arcname = "python/" + str(file.relative_to(python_dir))
                zf.write(file, arcname)

    zip_size = zip_path.stat().st_size
    print(f"  Zipped size : {zip_size / 1024 / 1024:.1f} MB")

    return zip_path


def publish_layer(
    zip_path: Path,
    layer_name: str = LAYER_NAME,
    region: str = config.AWS_REGION,
    bucket: str = config.S3_BUCKET,
) -> dict:
    """
    Publish the layer zip to AWS Lambda.

    If the zip is ≤ 50 MB, uploads directly.
    If > 50 MB, uploads to S3 first and references by S3 URL
    (avoids API Gateway payload limits).

    Args:
        zip_path   : Path to layer.zip.
        layer_name : Name for the Lambda layer.
        region     : AWS region.
        bucket     : S3 bucket for staging large zips.

    Returns:
        Dict with: layer_name, layer_arn, layer_version_arn, version.
    """
    lmb = boto3.client("lambda", region_name=region)
    s3  = boto3.client("s3",     region_name=region)

    zip_size = zip_path.stat().st_size

    print(f"\n  Publishing layer '{layer_name}' ...")

    if zip_size <= MAX_DIRECT_UPLOAD_BYTES:
        # ── Direct upload ─────────────────────────────────────────────────────
        print(f"  Uploading directly ({zip_size / 1024 / 1024:.1f} MB) ...")
        with open(zip_path, "rb") as f:
            zip_bytes = f.read()

        response = lmb.publish_layer_version(
            LayerName=layer_name,
            Description=LAYER_DESCRIPTION,
            Content={"ZipFile": zip_bytes},
            CompatibleRuntimes=[RUNTIME],
        )
    else:
        # ── Upload to S3 first, then reference ───────────────────────────────
        s3_key = f"lambda-layers/{layer_name}.zip"
        print(
            f"  Zip is {zip_size / 1024 / 1024:.1f} MB — "
            f"uploading to S3 first: s3://{bucket}/{s3_key}"
        )
        s3.upload_file(str(zip_path), bucket, s3_key)
        print("  S3 upload complete.")

        response = lmb.publish_layer_version(
            LayerName=layer_name,
            Description=LAYER_DESCRIPTION,
            Content={"S3Bucket": bucket, "S3Key": s3_key},
            CompatibleRuntimes=[RUNTIME],
        )

    layer_arn         = response["LayerArn"]
    layer_version_arn = response["LayerVersionArn"]
    version           = response["Version"]

    return {
        "layer_name":        layer_name,
        "layer_arn":         layer_arn,
        "layer_version_arn": layer_version_arn,
        "version":           version,
    }


def create_lambda_layer(
    layer_name: str = LAYER_NAME,
    region: str = config.AWS_REGION,
    bucket: str = config.S3_BUCKET,
) -> dict:
    """
    Build and publish the Lambda dependency layer.

    Args:
        layer_name : Name for the Lambda layer.
        region     : AWS region.
        bucket     : S3 bucket used for large-zip staging.

    Returns:
        Dict with: layer_name, layer_arn, layer_version_arn, version.
    """
    print(f"\n{'='*60}")
    print(f"  Build Lambda Layer: {layer_name}")
    print(f"{'='*60}")
    print(f"  Runtime  : {RUNTIME}")
    print(f"  Platform : manylinux2014_x86_64  (Lambda-compatible)")

    with tempfile.TemporaryDirectory() as tmp:
        build_dir = Path(tmp)
        zip_path  = build_layer_zip(build_dir)
        result    = publish_layer(zip_path, layer_name, region, bucket)

    print(f"\n{'='*60}")
    print(f"  Lambda Layer Published")
    print(f"{'='*60}")
    print(f"  Layer name    : {result['layer_name']}")
    print(f"  Version       : {result['version']}")
    print(f"  Layer ARN     : {result['layer_arn']}")
    print(f"  Version ARN   : {result['layer_version_arn']}")
    print(f"\n  Reference this layer ARN when creating the Lambda function.")
    print(f"{'='*60}")

    return result


if __name__ == "__main__":
    result = create_lambda_layer()
    sys.exit(0 if result["layer_version_arn"] else 1)
