"""
create_lambda.py — Phase 7: Create Lambda Function

Packages lambda/handler.py into a zip and creates (or updates) the
fraud-detector Lambda function.

What this script does:
  1. Zip lambda/handler.py → deployment.zip
  2. Create the Lambda function (or update its code if it already exists)
  3. Set environment variables: S3_BUCKET, MODEL_PREFIX, DYNAMODB_TABLE,
     SNS_TOPIC_ARN, AWS_REGION
  4. Attach the dependency layer published by create_lambda_layer.py

Function configuration:
    Runtime    : python3.12
    Handler    : handler.lambda_handler
    Memory     : 512 MB   (models need headroom; cold start ~6 s)
    Timeout    : 30 s     (S3 download on cold start takes ~3–5 s)

Run:
    python infrastructure/create_lambda.py \\
        --role-arn  arn:aws:iam::ACCOUNT:role/fraud-detector-role \\
        --layer-arn arn:aws:lambda:us-east-1:ACCOUNT:layer:fraud-detector-dependencies:1 \\
        --topic-arn arn:aws:sns:us-east-1:ACCOUNT:fraud-alerts

Or call create_lambda() programmatically from run_infrastructure.py.

Idempotent: updates function code and configuration if already deployed.
"""

import argparse
import io
import sys
import time
import zipfile
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

FUNCTION_NAME    = config.LAMBDA_FUNCTION_NAME
HANDLER          = "handler.lambda_handler"
RUNTIME          = "python3.12"
MEMORY_MB        = 512
TIMEOUT_SECONDS  = 30


def _zip_handler() -> bytes:
    """
    Read lambda/handler.py and package it into an in-memory zip.

    Returns:
        Raw bytes of the deployment zip.
    """
    handler_path = PROJECT_ROOT / "lambda" / "handler.py"
    if not handler_path.exists():
        raise FileNotFoundError(
            f"lambda/handler.py not found at {handler_path}. "
            "Run from the project root or check Phase 7 setup."
        )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(handler_path, arcname="handler.py")

    zip_bytes = buf.getvalue()
    print(f"  Deployment zip: {len(zip_bytes) / 1024:.1f} KB  (handler.py only)")
    return zip_bytes


def create_lambda(
    role_arn:  str,
    layer_arn: str,
    topic_arn: str,
    function_name: str = FUNCTION_NAME,
    bucket:        str = config.S3_BUCKET,
    region:        str = config.AWS_REGION,
) -> dict:
    """
    Create or update the fraud-detector Lambda function.

    Args:
        role_arn      : ARN of the IAM execution role.
        layer_arn     : Full version ARN of the dependency layer.
        topic_arn     : ARN of the SNS fraud-alerts topic.
        function_name : Lambda function name.
        bucket        : S3 bucket containing model artifacts.
        region        : AWS region.

    Returns:
        Dict with: function_name, function_arn.
    """
    lmb = boto3.client("lambda", region_name=region)

    env_vars = {
        "S3_BUCKET":      bucket,
        "MODEL_PREFIX":   config.MODEL_PREFIX,
        "DYNAMODB_TABLE": config.DYNAMODB_TABLE,
        "SNS_TOPIC_ARN":  topic_arn,
        # AWS_REGION is reserved by Lambda — it is set automatically
        # and cannot be overridden. handler.py reads it via os.environ.
    }

    print(f"\n{'='*60}")
    print(f"  Create Lambda Function: {function_name}")
    print(f"{'='*60}")
    print(f"  Runtime  : {RUNTIME}")
    print(f"  Handler  : {HANDLER}")
    print(f"  Memory   : {MEMORY_MB} MB")
    print(f"  Timeout  : {TIMEOUT_SECONDS} s")
    print(f"  Role ARN : {role_arn}")
    print(f"  Layer    : {layer_arn}")

    zip_bytes = _zip_handler()

    # ── Check if function already exists ──────────────────────────────────────
    try:
        existing = lmb.get_function(FunctionName=function_name)
        function_arn = existing["Configuration"]["FunctionArn"]
        print(f"\n  Function already exists — updating code and configuration ...")

        # Update code
        lmb.update_function_code(
            FunctionName=function_name,
            ZipFile=zip_bytes,
        )

        # Wait for code update to complete
        _wait_for_update(lmb, function_name)

        # Update configuration
        lmb.update_function_configuration(
            FunctionName=function_name,
            Role=role_arn,
            Handler=HANDLER,
            Runtime=RUNTIME,
            MemorySize=MEMORY_MB,
            Timeout=TIMEOUT_SECONDS,
            Environment={"Variables": env_vars},
            Layers=[layer_arn],
        )

        _wait_for_update(lmb, function_name)
        print(f"  Function updated.")

    except ClientError as exc:
        if exc.response["Error"]["Code"] != "ResourceNotFoundException":
            raise

        # Create new function
        print("\n  Function not found — creating ...")
        response = lmb.create_function(
            FunctionName=function_name,
            Runtime=RUNTIME,
            Role=role_arn,
            Handler=HANDLER,
            Code={"ZipFile": zip_bytes},
            Description="Fraud detection inference — XGBoost + Isolation Forest",
            Timeout=TIMEOUT_SECONDS,
            MemorySize=MEMORY_MB,
            Environment={"Variables": env_vars},
            Layers=[layer_arn],
        )
        function_arn = response["FunctionArn"]

        # Wait for function to become Active
        _wait_for_active(lmb, function_name)

    print(f"\n{'='*60}")
    print(f"  Lambda Function Ready")
    print(f"{'='*60}")
    print(f"  Function name : {function_name}")
    print(f"  Function ARN  : {function_arn}")
    print(f"\n  Environment variables set:")
    for k, v in env_vars.items():
        print(f"    {k} = {v}")
    print(f"{'='*60}")

    return {"function_name": function_name, "function_arn": function_arn}


def _wait_for_update(lmb, function_name: str) -> None:
    """Wait until a function update (code or config) completes."""
    for _ in range(30):
        state = lmb.get_function_configuration(FunctionName=function_name)
        update_status = state.get("LastUpdateStatus", "Successful")
        if update_status in ("Successful", "Failed"):
            break
        print(f"    Update status: {update_status} — waiting ...")
        time.sleep(3)


def _wait_for_active(lmb, function_name: str) -> None:
    """Wait until a newly created function reaches Active state."""
    print("  Waiting for function to become Active ...")
    for _ in range(30):
        state = lmb.get_function(FunctionName=function_name)
        status = state["Configuration"]["State"]
        if status == "Active":
            break
        print(f"    State: {status} — waiting ...")
        time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create or update the fraud-detector Lambda function."
    )
    parser.add_argument("--role-arn",  required=True, help="IAM execution role ARN")
    parser.add_argument("--layer-arn", required=True, help="Lambda layer version ARN")
    parser.add_argument("--topic-arn", required=True, help="SNS topic ARN for alerts")
    args = parser.parse_args()

    result = create_lambda(
        role_arn=args.role_arn,
        layer_arn=args.layer_arn,
        topic_arn=args.topic_arn,
    )
    sys.exit(0 if result["function_arn"] else 1)
