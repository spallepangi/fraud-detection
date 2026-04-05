"""
run_infrastructure.py — Phase 7: Orchestrate All Infrastructure Steps

Runs all six infrastructure creation scripts in the correct dependency order,
threading outputs (ARNs, IDs) from earlier steps into later ones.

Execution order:
  Step 1 — DynamoDB table
  Step 2 — SNS topic + email subscription
  Step 3 — IAM execution role
  Step 4 — Lambda dependency layer   (takes 2–5 min, downloads ~200 MB)
  Step 5 — Lambda function
  Step 6 — API Gateway

Each step is idempotent: already-existing resources are reused, not recreated.
The full run takes approximately 5–10 minutes (layer build dominates).

Run:
    python infrastructure/run_infrastructure.py

Output is written to infrastructure/deployment_outputs.json so you can
retrieve the API URL and ARNs without re-running everything.
"""

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from infrastructure.create_dynamodb    import create_dynamodb_table
from infrastructure.create_sns         import create_sns_topic
from infrastructure.create_lambda_role import create_lambda_role
from infrastructure.create_lambda_layer import create_lambda_layer
from infrastructure.create_lambda      import create_lambda
from infrastructure.create_api_gateway import create_api_gateway

OUTPUTS_PATH = PROJECT_ROOT / "infrastructure" / "deployment_outputs.json"


def _banner(step: int, title: str) -> None:
    print(f"\n{'#'*60}")
    print(f"  STEP {step}: {title}")
    print(f"{'#'*60}")


def run_all() -> dict:
    """
    Create all AWS infrastructure components in dependency order.

    Returns:
        Dict of all deployment outputs (ARNs, URLs, names).
    """
    outputs = {}
    overall_start = time.perf_counter()

    # ─────────────────────────────────────────────────────────────────────────
    # Step 1 — DynamoDB
    # ─────────────────────────────────────────────────────────────────────────
    _banner(1, "DynamoDB Table")
    t0 = time.perf_counter()
    dynamo = create_dynamodb_table()
    outputs["dynamodb"] = dynamo
    print(f"\n  ✓ Step 1 complete ({time.perf_counter() - t0:.1f}s)")

    # ─────────────────────────────────────────────────────────────────────────
    # Step 2 — SNS
    # ─────────────────────────────────────────────────────────────────────────
    _banner(2, "SNS Topic + Email Subscription")
    t0 = time.perf_counter()
    sns = create_sns_topic()
    outputs["sns"] = sns
    print(f"\n  ✓ Step 2 complete ({time.perf_counter() - t0:.1f}s)")

    # ─────────────────────────────────────────────────────────────────────────
    # Step 3 — IAM Role
    # ─────────────────────────────────────────────────────────────────────────
    _banner(3, "IAM Execution Role")
    t0 = time.perf_counter()
    role = create_lambda_role()
    outputs["role"] = role
    print(f"\n  ✓ Step 3 complete ({time.perf_counter() - t0:.1f}s)")

    # ─────────────────────────────────────────────────────────────────────────
    # Step 4 — Lambda Layer  (slowest step — downloads and zips ~200 MB)
    # ─────────────────────────────────────────────────────────────────────────
    _banner(4, "Lambda Dependency Layer (this takes 2–5 minutes)")
    t0 = time.perf_counter()
    layer = create_lambda_layer()
    outputs["layer"] = layer
    print(f"\n  ✓ Step 4 complete ({time.perf_counter() - t0:.1f}s)")

    # ─────────────────────────────────────────────────────────────────────────
    # Step 5 — Lambda Function
    # ─────────────────────────────────────────────────────────────────────────
    _banner(5, "Lambda Function")
    t0 = time.perf_counter()
    function = create_lambda(
        role_arn=role["role_arn"],
        layer_arn=layer["layer_version_arn"],
        topic_arn=sns["topic_arn"],
    )
    outputs["lambda"] = function
    print(f"\n  ✓ Step 5 complete ({time.perf_counter() - t0:.1f}s)")

    # ─────────────────────────────────────────────────────────────────────────
    # Step 6 — API Gateway
    # ─────────────────────────────────────────────────────────────────────────
    _banner(6, "API Gateway")
    t0 = time.perf_counter()
    api = create_api_gateway(function_arn=function["function_arn"])
    outputs["api_gateway"] = api
    print(f"\n  ✓ Step 6 complete ({time.perf_counter() - t0:.1f}s)")

    # ─────────────────────────────────────────────────────────────────────────
    # Save outputs
    # ─────────────────────────────────────────────────────────────────────────
    OUTPUTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS_PATH, "w") as f:
        json.dump(outputs, f, indent=2)

    elapsed = time.perf_counter() - overall_start

    print(f"\n{'='*60}")
    print(f"  All Infrastructure Ready")
    print(f"{'='*60}")
    print(f"  DynamoDB table  : {dynamo['table_name']}")
    print(f"  SNS topic       : {sns['topic_arn']}")
    print(f"  IAM role        : {role['role_arn']}")
    print(f"  Lambda layer    : v{layer['version']}  {layer['layer_arn']}")
    print(f"  Lambda function : {function['function_arn']}")
    print(f"  API invoke URL  : {api['invoke_url']}")
    print(f"\n  Outputs saved to: {OUTPUTS_PATH}")
    print(f"  Total time      : {elapsed:.0f}s")
    print(f"\n  *** REMINDER ***")
    print(f"  Check your email and confirm the SNS subscription")
    print(f"  before fraud alerts will be delivered.")
    print(f"{'='*60}")

    return outputs


if __name__ == "__main__":
    outputs = run_all()
    sys.exit(0)
