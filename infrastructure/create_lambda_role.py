"""
create_lambda_role.py — Phase 7: Create IAM Role for Lambda

Creates an IAM execution role for the fraud-detector Lambda function with
least-privilege permissions:

  Managed policy (AWS-provided):
    - AWSLambdaBasicExecutionRole  → CloudWatch Logs (write Lambda output)

  Inline policy (fraud-detector-policy):
    - s3:GetObject         on s3://fraud-detect-skpml/models/*
    - dynamodb:PutItem     on the fraud-detection-results table
    - sns:Publish          on the fraud-alerts topic

Run:
    python infrastructure/create_lambda_role.py

Idempotent: safe to run multiple times — skips creation if role already exists.

NOTE: Your IAM user (skp-ml) needs these permissions to run this script:
    iam:CreateRole, iam:AttachRolePolicy, iam:PutRolePolicy, iam:GetRole
    If you get AccessDenied, attach AWSIAMFullAccess to skp-ml in the console.
"""

import json
import sys
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

ROLE_NAME = "fraud-detector-role"

TRUST_POLICY = {
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Principal": {"Service": "lambda.amazonaws.com"},
            "Action":    "sts:AssumeRole",
        }
    ],
}


def _build_inline_policy(bucket: str, region: str, account_id: str) -> dict:
    """Build the least-privilege inline policy for the Lambda function."""
    table_arn = (
        f"arn:aws:dynamodb:{region}:{account_id}:table/{config.DYNAMODB_TABLE}"
    )
    sns_arn = (
        f"arn:aws:sns:{region}:{account_id}:{config.SNS_TOPIC_NAME}"
    )
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                # Download model artifacts from S3
                "Sid":      "S3GetModels",
                "Effect":   "Allow",
                "Action":   ["s3:GetObject"],
                "Resource": f"arn:aws:s3:::{bucket}/{config.MODEL_PREFIX}*",
            },
            {
                # Write every scoring result to DynamoDB
                "Sid":      "DynamoDBPutItem",
                "Effect":   "Allow",
                "Action":   ["dynamodb:PutItem"],
                "Resource": table_arn,
            },
            {
                # Emit custom metrics for fraud rate and latency monitoring
                "Sid":      "CloudWatchMetrics",
                "Effect":   "Allow",
                "Action":   ["cloudwatch:PutMetricData"],
                "Resource": "*",
            },
            {
                # Publish fraud alert emails via SNS
                "Sid":      "SNSPublish",
                "Effect":   "Allow",
                "Action":   ["sns:Publish"],
                "Resource": sns_arn,
            },
        ],
    }


def create_lambda_role(
    role_name: str = ROLE_NAME,
    bucket: str = config.S3_BUCKET,
    region: str = config.AWS_REGION,
) -> dict:
    """
    Create the IAM execution role for the fraud-detector Lambda.

    Args:
        role_name : Name for the IAM role.
        bucket    : S3 bucket name (used in inline policy resource ARN).
        region    : AWS region.

    Returns:
        Dict with: role_name, role_arn.
    """
    iam = boto3.client("iam")
    sts = boto3.client("sts")

    account_id = sts.get_caller_identity()["Account"]

    print(f"\n{'='*60}")
    print(f"  Create Lambda IAM Role")
    print(f"{'='*60}")
    print(f"  Role    : {role_name}")
    print(f"  Account : {account_id}")
    print(f"  Region  : {region}")

    # ── Check if role already exists ──────────────────────────────────────────
    try:
        response = iam.get_role(RoleName=role_name)
        role_arn = response["Role"]["Arn"]
        print(f"\n  Role already exists.")
        print(f"  ARN: {role_arn}")
        print(f"  Updating inline policy to ensure it is current ...")

        # Always refresh the inline policy in case config changed
        inline_policy = _build_inline_policy(bucket, region, account_id)
        iam.put_role_policy(
            RoleName=role_name,
            PolicyName="fraud-detector-policy",
            PolicyDocument=json.dumps(inline_policy),
        )
        print(f"  Inline policy refreshed.")

        print(f"\n{'='*60}")
        print(f"  Role ARN: {role_arn}")
        print(f"{'='*60}")
        return {"role_name": role_name, "role_arn": role_arn}

    except ClientError as exc:
        if exc.response["Error"]["Code"] != "NoSuchEntity":
            raise

    # ── Create role with trust policy ─────────────────────────────────────────
    print("\n  Role not found — creating ...")

    response = iam.create_role(
        RoleName=role_name,
        AssumeRolePolicyDocument=json.dumps(TRUST_POLICY),
        Description="Execution role for the fraud-detector Lambda function",
    )
    role_arn = response["Role"]["Arn"]

    # ── Attach AWS managed policy for CloudWatch Logs ─────────────────────────
    iam.attach_role_policy(
        RoleName=role_name,
        PolicyArn="arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole",
    )
    print("  Attached AWSLambdaBasicExecutionRole (CloudWatch Logs)")

    # ── Attach inline policy for S3 / DynamoDB / SNS ──────────────────────────
    inline_policy = _build_inline_policy(bucket, region, account_id)
    iam.put_role_policy(
        RoleName=role_name,
        PolicyName="fraud-detector-policy",
        PolicyDocument=json.dumps(inline_policy),
    )
    print("  Attached inline policy: S3 GetObject, DynamoDB PutItem, SNS Publish")

    # IAM role propagation takes a few seconds — wait before Lambda uses it
    import time
    print("  Waiting 10 s for IAM role to propagate ...")
    time.sleep(10)

    print(f"\n{'='*60}")
    print(f"  Lambda IAM Role Ready")
    print(f"{'='*60}")
    print(f"  Role name : {role_name}")
    print(f"  Role ARN  : {role_arn}")
    print(f"\n  Permissions granted:")
    print(f"    s3:GetObject       → s3://{bucket}/{config.MODEL_PREFIX}*")
    print(f"    dynamodb:PutItem   → {config.DYNAMODB_TABLE}")
    print(f"    sns:Publish        → {config.SNS_TOPIC_NAME}")
    print(f"    CloudWatch Logs    → (via AWSLambdaBasicExecutionRole)")
    print(f"{'='*60}")

    return {"role_name": role_name, "role_arn": role_arn}


if __name__ == "__main__":
    result = create_lambda_role()
    sys.exit(0 if result["role_arn"] else 1)
