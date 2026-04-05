"""
create_cloudwatch.py — Phase 8: CloudWatch Monitoring Infrastructure

Creates a CloudWatch dashboard, four operational alarms, and a model drift
detection function for the fraud detection system.

The FOUR GOLDEN SIGNALS of monitoring (Google SRE Book):
  1. Latency   — how long requests take (Widget 3: p50/p99 duration, Alarm 2)
  2. Traffic   — how many requests arrive (Widget 1: invocation count)
  3. Errors    — how many requests fail (Widget 2: error rate, Alarm 1)
  4. Saturation — how full the system is (Widget 5: DynamoDB write success)

Custom business signal (unique to ML systems):
  5. Fraud rate — what fraction of transactions are flagged (Widget 4, Alarm 4)
     This is not in the four golden signals but is critical for model health.

Run:
    python infrastructure/create_cloudwatch.py
"""

import json
import sys
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import boto3
import matplotlib
import matplotlib.pyplot as plt
from botocore.exceptions import ClientError

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

DASHBOARD_NAME = "fraud-detection-dashboard"
FUNCTION_NAME  = config.LAMBDA_FUNCTION_NAME
TABLE_NAME     = config.DYNAMODB_TABLE
REGION         = config.AWS_REGION

FIGURES_DIR = PROJECT_ROOT / "notebooks" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Baseline fraud rate from training data: 492 fraud / 284,807 total = 0.001727
BASELINE_FRAUD_RATE = 492 / 284_807


# ─────────────────────────────────────────────────────────────────────────────
# Dashboard
# ─────────────────────────────────────────────────────────────────────────────

def create_dashboard(cw, region: str = REGION) -> str:
    """
    Create a CloudWatch dashboard with five monitoring widgets.

    Widget layout (3-column grid, each widget 8 units wide):
      Row 1: [Invocations] [Error Rate] [Latency p50/p99]
      Row 2: [Fraud Rate %] [DynamoDB Write Success]

    Returns:
        Dashboard URL for the AWS console.
    """
    dashboard_body = {
        "widgets": [
            # ── Widget 1: Lambda invocation count ────────────────────────────
            {
                "type":   "metric",
                "x": 0, "y": 0, "width": 8, "height": 6,
                "properties": {
                    "title":   "Lambda Invocations / min",
                    "view":    "timeSeries",
                    "stacked": False,
                    "metrics": [
                        ["AWS/Lambda", "Invocations",
                         "FunctionName", FUNCTION_NAME,
                         {"stat": "Sum", "period": 60, "label": "Invocations"}],
                    ],
                    "period": 60,
                    "region": region,
                    "yAxis": {"left": {"min": 0}},
                },
            },

            # ── Widget 2: Lambda error rate ───────────────────────────────────
            {
                "type":   "metric",
                "x": 8, "y": 0, "width": 8, "height": 6,
                "properties": {
                    "title":   "Lambda Errors / min",
                    "view":    "timeSeries",
                    "stacked": False,
                    "metrics": [
                        ["AWS/Lambda", "Errors",
                         "FunctionName", FUNCTION_NAME,
                         {"stat": "Sum", "period": 60, "color": "#e74c3c",
                          "label": "Errors"}],
                    ],
                    "period": 60,
                    "region": region,
                    "annotations": {
                        "horizontal": [
                            {"value": 5, "label": "Alert threshold",
                             "color": "#e74c3c", "fill": "above"}
                        ]
                    },
                    "yAxis": {"left": {"min": 0}},
                },
            },

            # ── Widget 3: Lambda latency p50 / p99 ───────────────────────────
            {
                "type":   "metric",
                "x": 16, "y": 0, "width": 8, "height": 6,
                "properties": {
                    "title":   "Lambda Duration (ms)",
                    "view":    "timeSeries",
                    "stacked": False,
                    "metrics": [
                        ["AWS/Lambda", "Duration",
                         "FunctionName", FUNCTION_NAME,
                         {"stat": "p50",  "period": 60, "label": "p50"}],
                        ["AWS/Lambda", "Duration",
                         "FunctionName", FUNCTION_NAME,
                         {"stat": "p99",  "period": 60, "label": "p99",
                          "color": "#e67e22"}],
                    ],
                    "period": 60,
                    "region": region,
                    "annotations": {
                        "horizontal": [
                            {"value": 5000, "label": "p99 alert threshold",
                             "color": "#e74c3c"}
                        ]
                    },
                    "yAxis": {"left": {"min": 0}},
                },
            },

            # ── Widget 4: Fraud rate % (metric math) ─────────────────────────
            # Computes: fraud_flagged / total_scored × 100
            # Uses custom metrics emitted from handler.py via _emit_metrics()
            {
                "type":   "metric",
                "x": 0, "y": 6, "width": 12, "height": 6,
                "properties": {
                    "title":   "Fraud Rate (%)",
                    "view":    "timeSeries",
                    "stacked": False,
                    "metrics": [
                        ["FraudDetection", "fraud_flagged",
                         {"id": "m1", "visible": False, "period": 900,
                          "stat": "Sum"}],
                        ["FraudDetection", "total_scored",
                         {"id": "m2", "visible": False, "period": 900,
                          "stat": "Sum"}],
                        [{"expression": "100*(m1/m2)", "id": "e1",
                          "label": "Fraud Rate %", "color": "#8e44ad"}],
                    ],
                    "period": 900,
                    "region": region,
                    "annotations": {
                        "horizontal": [
                            {"value": 10, "label": "10% alert threshold",
                             "color": "#e74c3c"}
                        ]
                    },
                    "yAxis": {"left": {"min": 0}},
                },
            },

            # ── Widget 5: DynamoDB write success rate ─────────────────────────
            {
                "type":   "metric",
                "x": 12, "y": 6, "width": 12, "height": 6,
                "properties": {
                    "title":   "DynamoDB PutItem Success",
                    "view":    "timeSeries",
                    "stacked": False,
                    "metrics": [
                        ["AWS/DynamoDB", "SuccessfulRequestLatency",
                         "TableName", TABLE_NAME, "Operation", "PutItem",
                         {"stat": "SampleCount", "period": 60,
                          "label": "Successful writes"}],
                    ],
                    "period": 60,
                    "region": region,
                    "yAxis": {"left": {"min": 0}},
                },
            },
        ]
    }

    cw.put_dashboard(
        DashboardName=DASHBOARD_NAME,
        DashboardBody=json.dumps(dashboard_body),
    )

    url = (
        f"https://{region}.console.aws.amazon.com/cloudwatch/home"
        f"?region={region}#dashboards:name={DASHBOARD_NAME}"
    )
    print(f"  Dashboard created: {DASHBOARD_NAME}")
    print(f"  Console URL: {url}")
    return url


# ─────────────────────────────────────────────────────────────────────────────
# Alarms
# ─────────────────────────────────────────────────────────────────────────────

def create_alarms(cw, sns_arn: str, region: str = REGION) -> list[dict]:
    """
    Create four CloudWatch alarms covering error rate, latency, silence,
    and fraud rate.

    FOUR GOLDEN SIGNALS mapped to alarms:
      Errors      → Alarm 1 (high error rate)
      Latency     → Alarm 2 (high p99 duration)
      Traffic     → Alarm 3 (no invocations — silence detection)
      Saturation  → covered by DynamoDB widget, no alarm for this demo
      Fraud rate  → Alarm 4 (business-level signal, not a golden signal)

    Args:
        cw      : CloudWatch client.
        sns_arn : SNS topic ARN for alarm notifications.
        region  : AWS region.

    Returns:
        List of dicts with alarm_name and arn for each alarm created.
    """
    alarms = []

    # ── Alarm 1: High error rate ──────────────────────────────────────────────
    name1 = "fraud-detector-high-error-rate"
    cw.put_metric_alarm(
        AlarmName=name1,
        AlarmDescription=(
            "Lambda errors exceed 10 in a 5-minute window. "
            "Likely cause: model artifact loading failure, "
            "DynamoDB write failure, or unhandled exception."
        ),
        Namespace="AWS/Lambda",
        MetricName="Errors",
        Dimensions=[{"Name": "FunctionName", "Value": FUNCTION_NAME}],
        Period=300,
        EvaluationPeriods=1,
        Threshold=10,
        ComparisonOperator="GreaterThanThreshold",
        Statistic="Sum",
        TreatMissingData="notBreaching",
        AlarmActions=[sns_arn],
        OKActions=[sns_arn],
    )
    alarms.append({"name": name1})

    # ── Alarm 2: High p99 latency ─────────────────────────────────────────────
    name2 = "fraud-detector-high-latency"
    cw.put_metric_alarm(
        AlarmName=name2,
        AlarmDescription=(
            "p99 Lambda duration exceeds 5000 ms for 3 consecutive minutes. "
            "Cold starts alone should not trigger this — only sustained "
            "warm-invocation slowness indicates a real problem."
        ),
        Namespace="AWS/Lambda",
        MetricName="Duration",
        Dimensions=[{"Name": "FunctionName", "Value": FUNCTION_NAME}],
        Period=60,
        EvaluationPeriods=3,
        Threshold=5000,
        ComparisonOperator="GreaterThanThreshold",
        ExtendedStatistic="p99",
        TreatMissingData="notBreaching",
        AlarmActions=[sns_arn],
    )
    alarms.append({"name": name2})

    # ── Alarm 3: No invocations (silence detection) ───────────────────────────
    name3 = "fraud-detector-no-invocations"
    cw.put_metric_alarm(
        AlarmName=name3,
        AlarmDescription=(
            "Zero Lambda invocations for 60 consecutive minutes. "
            "Either the API is down, all traffic stopped, or the "
            "alarm is outside business hours (8am–8pm UTC)."
        ),
        Namespace="AWS/Lambda",
        MetricName="Invocations",
        Dimensions=[{"Name": "FunctionName", "Value": FUNCTION_NAME}],
        Period=3600,
        EvaluationPeriods=1,
        Threshold=1,
        ComparisonOperator="LessThanThreshold",
        Statistic="Sum",
        TreatMissingData="breaching",
        AlarmActions=[sns_arn],
    )
    alarms.append({"name": name3})

    # ── Alarm 4: High fraud rate (metric math) ────────────────────────────────
    # Fires when fraud_flagged / total_scored > 10% in any 15-minute window.
    # This detects: a fraud surge (real), or a model malfunction (model
    # suddenly flagging everything).
    name4 = "fraud-detector-high-fraud-rate"
    cw.put_metric_alarm(
        AlarmName=name4,
        AlarmDescription=(
            "Fraud rate exceeds 10% in a 15-minute window. "
            "Possible causes: fraud surge (real attack), model drift, "
            "or Lambda bug causing all transactions to be flagged."
        ),
        Metrics=[
            {
                "Id": "m1",
                "MetricStat": {
                    "Metric": {
                        "Namespace":  "FraudDetection",
                        "MetricName": "fraud_flagged",
                    },
                    "Period": 900,
                    "Stat":   "Sum",
                },
                "ReturnData": False,
            },
            {
                "Id": "m2",
                "MetricStat": {
                    "Metric": {
                        "Namespace":  "FraudDetection",
                        "MetricName": "total_scored",
                    },
                    "Period": 900,
                    "Stat":   "Sum",
                },
                "ReturnData": False,
            },
            {
                "Id":         "e1",
                "Expression": "100*(m1/m2)",
                "Label":      "Fraud Rate %",
                "ReturnData": True,
            },
        ],
        EvaluationPeriods=1,
        Threshold=10.0,
        ComparisonOperator="GreaterThanThreshold",
        TreatMissingData="notBreaching",
        AlarmActions=[sns_arn],
    )
    alarms.append({"name": name4})

    # Retrieve final alarm ARNs
    names    = [a["name"] for a in alarms]
    response = cw.describe_alarms(AlarmNames=names)
    arn_map  = {
        a["AlarmName"]: a["AlarmArn"]
        for a in response.get("MetricAlarms", [])
        + response.get("CompositeAlarms", [])
    }

    for a in alarms:
        a["arn"]   = arn_map.get(a["name"], "unknown")
        a["state"] = next(
            (x["StateValue"] for x in response.get("MetricAlarms", [])
             if x["AlarmName"] == a["name"]),
            "INSUFFICIENT_DATA",
        )

    return alarms


# ─────────────────────────────────────────────────────────────────────────────
# Drift detection
# ─────────────────────────────────────────────────────────────────────────────

def check_model_drift(
    region: str = REGION,
    table_name: str = TABLE_NAME,
    lookback_days: int = 7,
) -> dict:
    """
    Detect model drift by comparing the live fraud rate to the training baseline.

    TWO TYPES OF MODEL DRIFT:
    1. DATA DRIFT — the distribution of input features shifts.
       Example: fraudsters start using new card types not in training data.
       How it shows up here: fraud_probability values cluster near 0.5
       (model is uncertain) even for transactions that should be obvious.
       The hourly fraud rate may stay stable while prediction confidence falls.

    2. CONCEPT DRIFT — the relationship between features and fraud changes.
       Example: V14=-8 used to always mean fraud, now it appears in normal
       transactions too (fraudsters adapted).
       How it shows up here: the fraud RATE drops (model misses new fraud
       patterns) or spikes (model flags new normal behaviour as fraud).
       This is what we measure here.

    Baseline: 0.1727% fraud rate from the 2013 Kaggle dataset.
    If live rate is 5× baseline → warning. 10× → critical alert.

    Saves a time-series plot to notebooks/figures/fraud_rate_timeseries.png.

    Returns:
        Dict with: baseline_rate, observed_rate, ratio, status, record_count.
    """
    dynamodb = boto3.resource("dynamodb", region_name=region)
    table    = dynamodb.Table(table_name)

    cutoff = (
        datetime.now(timezone.utc) - timedelta(days=lookback_days)
    ).isoformat()

    print(f"\n  Querying DynamoDB for records since {cutoff} ...")

    # Scan with filter (acceptable at our data volume; use GSI + query at scale)
    items     = []
    scan_kwargs = {
        "FilterExpression": boto3.dynamodb.conditions.Attr("scored_at").gte(cutoff),
        "ProjectionExpression": "scored_at, is_fraud, fraud_probability",
    }

    while True:
        response = table.scan(**scan_kwargs)
        items.extend(response.get("Items", []))
        last_key = response.get("LastEvaluatedKey")
        if not last_key:
            break
        scan_kwargs["ExclusiveStartKey"] = last_key

    print(f"  Records found: {len(items)}")

    if len(items) < 5:
        print("  Insufficient data for drift analysis (< 5 records).")
        print("  Run the live API tests to generate more traffic, then re-run.")
        return {
            "baseline_rate": BASELINE_FRAUD_RATE,
            "observed_rate": None,
            "ratio":         None,
            "status":        "INSUFFICIENT_DATA",
            "record_count":  len(items),
        }

    total_scored = len(items)
    total_fraud  = sum(1 for item in items if int(item.get("is_fraud", 0)) == 1)
    observed_rate = total_fraud / total_scored if total_scored > 0 else 0
    ratio         = observed_rate / BASELINE_FRAUD_RATE if BASELINE_FRAUD_RATE > 0 else 0

    # ── Drift severity ────────────────────────────────────────────────────────
    if ratio >= 10:
        status = "CRITICAL"
        msg    = (
            f"  *** CRITICAL DRIFT ALERT ***\n"
            f"  Live fraud rate is {ratio:.1f}× the training baseline.\n"
            f"  Either a major fraud surge is occurring or the model is\n"
            f"  systematically misclassifying.  Investigate immediately."
        )
    elif ratio >= 5:
        status = "WARNING"
        msg    = (
            f"  *** DRIFT WARNING ***\n"
            f"  Live fraud rate is {ratio:.1f}× the training baseline.\n"
            f"  Consider reviewing recent false positives and retraining."
        )
    else:
        status = "OK"
        msg    = f"  Fraud rate within expected range ({ratio:.2f}× baseline)."

    # ── Hourly time series ────────────────────────────────────────────────────
    hourly: dict[str, dict] = {}
    for item in items:
        ts    = item.get("scored_at", "")[:13]  # "YYYY-MM-DDTHH"
        bucket = hourly.setdefault(ts, {"total": 0, "fraud": 0})
        bucket["total"] += 1
        bucket["fraud"] += int(item.get("is_fraud", 0))

    hours       = sorted(hourly.keys())
    fraud_rates = [
        100 * hourly[h]["fraud"] / hourly[h]["total"]
        for h in hours
    ]

    if len(hours) >= 2:
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(range(len(hours)), fraud_rates, "o-", color="#8e44ad", linewidth=2,
                markersize=6, label="Hourly fraud rate %")
        ax.axhline(
            BASELINE_FRAUD_RATE * 100, color="#27ae60", linestyle="--",
            linewidth=1.5, label=f"Training baseline ({BASELINE_FRAUD_RATE*100:.3f}%)"
        )
        ax.axhline(
            BASELINE_FRAUD_RATE * 500, color="#f39c12", linestyle="--",
            linewidth=1.5, label="5× baseline (warning)"
        )
        ax.axhline(
            BASELINE_FRAUD_RATE * 1000, color="#e74c3c", linestyle="--",
            linewidth=1.5, label="10× baseline (critical)"
        )
        ax.set_xlabel("Hour")
        ax.set_ylabel("Fraud rate (%)")
        ax.set_title(f"Hourly Fraud Rate — Last {lookback_days} days")
        ax.set_xticks(range(len(hours)))
        ax.set_xticklabels(
            [h.replace("T", " ") for h in hours],
            rotation=45, ha="right", fontsize=8
        )
        ax.legend()
        plt.tight_layout()
        out = FIGURES_DIR / "fraud_rate_timeseries.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Time series saved → {out}")
    else:
        print("  Not enough hourly data for time series plot (need ≥ 2 hours).")

    # ── Print drift report ────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Model Drift Report")
    print(f"{'='*60}")
    print(f"  Records analysed  : {total_scored}")
    print(f"  Fraud detected    : {total_fraud}")
    print(f"  Observed rate     : {observed_rate*100:.4f}%")
    print(f"  Baseline rate     : {BASELINE_FRAUD_RATE*100:.4f}%")
    print(f"  Ratio             : {ratio:.2f}×")
    print(f"  Status            : {status}")
    print(msg)
    if status != "OK":
        print(f"\n  RECOMMENDATION: Review recent transactions in DynamoDB,")
        print(f"  check for distribution shift in V14 and V4 features,")
        print(f"  and consider retraining on recent labeled data.")
    print(f"{'='*60}")

    return {
        "baseline_rate": BASELINE_FRAUD_RATE,
        "observed_rate": observed_rate,
        "ratio":         ratio,
        "status":        status,
        "record_count":  total_scored,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def create_cloudwatch_infrastructure(
    region:  str = REGION,
    sns_arn: str = None,
) -> dict:
    """
    Orchestrate creation of the full CloudWatch monitoring stack.

    Args:
        region  : AWS region.
        sns_arn : SNS topic ARN for alarm notifications.
                  Defaults to reading from sns_arn.txt.

    Returns:
        Dict with dashboard_url, alarms, and drift report.
    """
    if sns_arn is None:
        sns_file = PROJECT_ROOT / "sns_arn.txt"
        if sns_file.exists():
            sns_arn = sns_file.read_text().strip()
        else:
            sts = boto3.client("sts")
            account_id = sts.get_caller_identity()["Account"]
            sns_arn = f"arn:aws:sns:{region}:{account_id}:{config.SNS_TOPIC_NAME}"

    cw = boto3.client("cloudwatch", region_name=region)

    print(f"\n{'='*60}")
    print(f"  Create CloudWatch Monitoring Infrastructure")
    print(f"{'='*60}")
    print(f"  Region    : {region}")
    print(f"  Function  : {FUNCTION_NAME}")
    print(f"  SNS topic : {sns_arn}")

    # ── Dashboard ─────────────────────────────────────────────────────────────
    print(f"\n--- Dashboard ---")
    dashboard_url = create_dashboard(cw, region)

    # ── Alarms ────────────────────────────────────────────────────────────────
    print(f"\n--- Alarms ---")
    alarms = create_alarms(cw, sns_arn, region)

    print(f"\n  Alarms created:")
    for a in alarms:
        print(f"    {a['name']}")
        print(f"      ARN  : {a['arn']}")
        print(f"      State: {a['state']}")

    # ── Drift detection ───────────────────────────────────────────────────────
    print(f"\n--- Model Drift Check ---")
    drift = check_model_drift(region, TABLE_NAME)

    print(f"\n{'='*60}")
    print(f"  CloudWatch Infrastructure Complete")
    print(f"{'='*60}")
    print(f"  Dashboard URL : {dashboard_url}")
    print(f"  Alarms created: {len(alarms)}")
    print(f"  Drift status  : {drift['status']}")
    print(f"{'='*60}")

    return {
        "dashboard_url": dashboard_url,
        "alarms":        alarms,
        "drift":         drift,
    }


if __name__ == "__main__":
    result = create_cloudwatch_infrastructure()
    sys.exit(0)
