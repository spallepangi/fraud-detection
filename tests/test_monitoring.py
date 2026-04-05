"""
test_monitoring.py — Phase 8: CloudWatch Monitoring Tests

Verifies that the monitoring infrastructure created by create_cloudwatch.py
is deployed correctly and that the system is emitting telemetry.

Run:
    pytest tests/test_monitoring.py -v --tb=short

Prerequisites:
    python infrastructure/create_cloudwatch.py must have been run first.
    tests/test_live_api.py must have been run to generate CloudWatch metrics.
"""

import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

REGION         = config.AWS_REGION
DASHBOARD_NAME = "fraud-detection-dashboard"
ALARM_NAMES    = [
    "fraud-detector-high-error-rate",
    "fraud-detector-high-latency",
    "fraud-detector-no-invocations",
    "fraud-detector-high-fraud-rate",
]


# ── Shared fixtures ───────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def cw():
    return boto3.client("cloudwatch", region_name=REGION)

@pytest.fixture(scope="session")
def dynamodb():
    return boto3.resource("dynamodb", region_name=REGION)


# ═════════════════════════════════════════════════════════════════════════════
# TEST 1 — CloudWatch dashboard exists
# ═════════════════════════════════════════════════════════════════════════════

def test_dashboard_exists(cw):
    """
    Verify the fraud-detection-dashboard was created in CloudWatch.

    The dashboard is the primary observability surface for on-call engineers.
    If it is missing, there is no quick visual way to diagnose incidents.
    This test acts as a deployment gate — it fails if create_cloudwatch.py
    was never run.
    """
    response   = cw.list_dashboards(DashboardNamePrefix="fraud-detection")
    dashboards = [d["DashboardName"] for d in response.get("DashboardEntries", [])]

    print(f"\n  Dashboards found: {dashboards}")
    assert DASHBOARD_NAME in dashboards, (
        f"Dashboard '{DASHBOARD_NAME}' not found. "
        "Run: python infrastructure/create_cloudwatch.py"
    )


# ═════════════════════════════════════════════════════════════════════════════
# TEST 2 — All four alarms exist
# ═════════════════════════════════════════════════════════════════════════════

def test_all_alarms_exist(cw):
    """
    Verify all four operational alarms are deployed in CloudWatch.

    Missing alarms mean missing on-call coverage.  If the high-error-rate
    alarm doesn't exist, no one gets paged when Lambda starts throwing
    exceptions.  This test verifies that the full alarm set is in place.
    """
    response     = cw.describe_alarms(AlarmNames=ALARM_NAMES)
    found_alarms = {
        a["AlarmName"]: a["StateValue"]
        for a in response.get("MetricAlarms", [])
    }

    print(f"\n  Alarms found:")
    for name in ALARM_NAMES:
        state = found_alarms.get(name, "MISSING")
        print(f"    {name}: {state}")

    for name in ALARM_NAMES:
        assert name in found_alarms, (
            f"Alarm '{name}' not found. "
            "Run: python infrastructure/create_cloudwatch.py"
        )


# ═════════════════════════════════════════════════════════════════════════════
# TEST 3 — Custom metrics are being emitted
# ═════════════════════════════════════════════════════════════════════════════

def test_custom_metrics_emitted(cw):
    """
    Verify that the Lambda function is emitting custom FraudDetection metrics.

    Custom metrics (fraud_flagged, total_scored, inference_latency_ms) are
    emitted from handler.py on every scoring invocation.  This test confirms
    at least one data point has been published in the last 24 hours.

    NOTE: CloudWatch metrics may take 2–5 minutes to appear after being
    emitted.  If this test fails immediately after running test_live_api.py,
    wait a few minutes and re-run.
    """
    now     = datetime.now(timezone.utc)
    start   = now - timedelta(hours=24)
    metrics = ["total_scored", "fraud_flagged", "inference_latency_ms"]
    results = {}

    for metric_name in metrics:
        response = cw.get_metric_statistics(
            Namespace="FraudDetection",
            MetricName=metric_name,
            StartTime=start,
            EndTime=now,
            Period=86400,   # one 24-hour bucket
            Statistics=["Sum", "SampleCount"],
        )
        datapoints    = response.get("Datapoints", [])
        results[metric_name] = {
            "datapoints": len(datapoints),
            "sum": sum(d.get("Sum", 0) for d in datapoints),
        }

    print(f"\n  Custom metrics in last 24 hours:")
    for name, data in results.items():
        print(f"    {name}: {data['datapoints']} datapoints, sum={data['sum']:.0f}")

    # At least one metric must have data (some may be zero if no fraud)
    total_count = sum(d["datapoints"] for d in results.values())
    assert total_count > 0, (
        "No FraudDetection metrics found in the last 24 hours. "
        "Ensure:\n"
        "  1. The Lambda IAM role has cloudwatch:PutMetricData permission\n"
        "     (run: python infrastructure/create_lambda_role.py)\n"
        "  2. The Lambda was redeployed with the updated handler.py\n"
        "     (run: python infrastructure/create_lambda.py ...)\n"
        "  3. At least one /score request was made after the redeploy\n"
        "  4. Wait 2-5 minutes for metrics to propagate to CloudWatch"
    )

    # total_scored should equal number of requests made
    assert results["total_scored"]["sum"] >= 1, "total_scored should be ≥ 1"


# ═════════════════════════════════════════════════════════════════════════════
# TEST 4 — DynamoDB has records from today
# ═════════════════════════════════════════════════════════════════════════════

def test_dynamodb_has_todays_records(dynamodb):
    """
    Verify the DynamoDB table contains records scored today (UTC).

    This is a data freshness test — it confirms the scoring pipeline is
    writing results and that the table is not stale.  In a production system
    this would be part of a daily health check that confirms the batch
    scoring job ran.

    Uses a DynamoDB Scan with FilterExpression on scored_at.  For production
    tables > 25 GB, replace with a GSI query on a date partition key.
    """
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    table = dynamodb.Table(config.DYNAMODB_TABLE)

    response = table.scan(
        FilterExpression=boto3.dynamodb.conditions.Attr("scored_at").begins_with(today),
        ProjectionExpression="transaction_id, scored_at, is_fraud",
    )
    items = response.get("Items", [])

    print(f"\n  Records scored today ({today}): {len(items)}")
    for item in items[:3]:
        print(f"    id={item['transaction_id'][:8]}...  "
              f"is_fraud={item['is_fraud']}  "
              f"at={item['scored_at'][11:19]}")

    assert len(items) > 0, (
        f"No DynamoDB records found for today ({today}). "
        "Run: pytest tests/test_live_api.py -v  to generate traffic."
    )
