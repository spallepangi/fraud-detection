"""
create_dynamodb.py — Phase 7: Create DynamoDB Table

Creates the fraud-detection-results table with:
  - Primary key: transaction_id (String)
  - Global Secondary Index: is_fraud → scored_at (for querying fraud cases)
  - Billing: PAY_PER_REQUEST (no capacity planning needed)

Run:
    python infrastructure/create_dynamodb.py

Idempotent: safe to run multiple times — skips creation if table already exists.
"""

import sys
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config


def create_dynamodb_table(
    table_name: str = config.DYNAMODB_TABLE,
    region: str = config.AWS_REGION,
) -> dict:
    """
    Create the DynamoDB table for storing fraud scoring results.

    Table design:
        PK  : transaction_id (S) — UUID generated at inference time
        GSI : is_fraud (N) as hash, scored_at (S) as range
              Allows querying: "give me all fraud cases since timestamp T"

    Args:
        table_name: Name of the DynamoDB table.
        region:     AWS region.

    Returns:
        Dict with: table_name, table_arn, status.
    """
    dynamodb = boto3.client("dynamodb", region_name=region)

    print(f"\n{'='*60}")
    print(f"  Create DynamoDB Table")
    print(f"{'='*60}")
    print(f"  Table  : {table_name}")
    print(f"  Region : {region}")

    # ── Check if table already exists ─────────────────────────────────────────
    try:
        response = dynamodb.describe_table(TableName=table_name)
        table_arn = response["Table"]["TableArn"]
        status    = response["Table"]["TableStatus"]
        print(f"\n  Table already exists (status={status})")
        print(f"  ARN: {table_arn}")
        print(f"\n  Nothing to do — skipping creation.")
        return {
            "table_name": table_name,
            "table_arn":  table_arn,
            "status":     status,
        }
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "ResourceNotFoundException":
            raise

    # ── Create table ──────────────────────────────────────────────────────────
    print("\n  Table not found — creating ...")

    response = dynamodb.create_table(
        TableName=table_name,
        BillingMode="PAY_PER_REQUEST",

        # Key schema: transaction_id as the partition key (no sort key)
        AttributeDefinitions=[
            {"AttributeName": "transaction_id", "AttributeType": "S"},
            {"AttributeName": "is_fraud",       "AttributeType": "N"},
            {"AttributeName": "scored_at",      "AttributeType": "S"},
        ],
        KeySchema=[
            {"AttributeName": "transaction_id", "KeyType": "HASH"},
        ],

        # GSI: query fraud cases sorted by time
        GlobalSecondaryIndexes=[
            {
                "IndexName": "is_fraud-scored_at-index",
                "KeySchema": [
                    {"AttributeName": "is_fraud",  "KeyType": "HASH"},
                    {"AttributeName": "scored_at", "KeyType": "RANGE"},
                ],
                "Projection": {"ProjectionType": "ALL"},
            },
        ],
    )

    table_arn = response["TableDescription"]["TableArn"]
    status    = response["TableDescription"]["TableStatus"]

    # ── Wait for ACTIVE status ────────────────────────────────────────────────
    print(f"  Waiting for table to become ACTIVE ...")
    waiter = dynamodb.get_waiter("table_exists")
    waiter.wait(TableName=table_name)

    # Refresh status after wait
    response  = dynamodb.describe_table(TableName=table_name)
    status    = response["Table"]["TableStatus"]
    table_arn = response["Table"]["TableArn"]

    print(f"\n{'='*60}")
    print(f"  DynamoDB Table Ready")
    print(f"{'='*60}")
    print(f"  Table  : {table_name}")
    print(f"  Status : {status}")
    print(f"  ARN    : {table_arn}")
    print(f"\n  GSI    : is_fraud-scored_at-index")
    print(f"  Query fraud cases: KeyConditionExpression=is_fraud=1")
    print(f"{'='*60}")

    return {
        "table_name": table_name,
        "table_arn":  table_arn,
        "status":     status,
    }


if __name__ == "__main__":
    result = create_dynamodb_table()
    sys.exit(0 if result["status"] == "ACTIVE" else 1)
