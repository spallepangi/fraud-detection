"""
create_api_gateway.py — Phase 7: Create HTTP API Gateway

Creates an AWS HTTP API (API Gateway v2) with a single route:
    POST /score  →  fraud-detector Lambda

HTTP API (v2) is used instead of REST API (v1) because it is:
  - Cheaper  : ~$1/million requests vs $3.50/million
  - Simpler  : no manual stage deployment, no method config per route
  - Faster   : lower added latency (~10 ms vs ~30 ms)

After creation the public endpoint is:
    https://<api-id>.execute-api.<region>.amazonaws.com/score

Run:
    python infrastructure/create_api_gateway.py --function-arn <ARN>

Or call create_api_gateway() programmatically from run_infrastructure.py.

Idempotent: skips creation if an API named fraud-detector-api already exists.
"""

import argparse
import sys
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

API_NAME = "fraud-detector-api"


def _find_existing_api(apigw, api_name: str) -> dict | None:
    """Return the first HTTP API with the given name, or None."""
    paginator = apigw.get_paginator("get_apis")
    for page in paginator.paginate():
        for api in page.get("Items", []):
            if api["Name"] == api_name and api["ProtocolType"] == "HTTP":
                return api
    return None


def create_api_gateway(
    function_arn: str,
    api_name:     str = API_NAME,
    region:       str = config.AWS_REGION,
) -> dict:
    """
    Create an HTTP API with POST /score routed to the Lambda function.

    Steps:
      1. Create the HTTP API
      2. Create a Lambda proxy integration
      3. Create the POST /score route
      4. Create the $default stage (auto-deploy on changes)
      5. Grant API Gateway permission to invoke Lambda

    Args:
        function_arn : Full ARN of the fraud-detector Lambda function.
        api_name     : Name for the API Gateway.
        region       : AWS region.

    Returns:
        Dict with: api_id, api_endpoint, invoke_url.
    """
    apigw = boto3.client("apigatewayv2", region_name=region)
    lmb   = boto3.client("lambda",       region_name=region)

    print(f"\n{'='*60}")
    print(f"  Create API Gateway: {api_name}")
    print(f"{'='*60}")
    print(f"  Type         : HTTP API (v2)")
    print(f"  Route        : POST /score")
    print(f"  Lambda target: {function_arn}")
    print(f"  Region       : {region}")

    # ── Check for existing API ────────────────────────────────────────────────
    existing = _find_existing_api(apigw, api_name)
    if existing:
        api_id       = existing["ApiId"]
        api_endpoint = existing["ApiEndpoint"]
        invoke_url   = f"{api_endpoint}/score"
        print(f"\n  API already exists (id={api_id}).")
        print(f"  Endpoint: {api_endpoint}")
        print(f"\n  Skipping creation — using existing API.")
        print(f"\n{'='*60}")
        print(f"  API Gateway Ready")
        print(f"{'='*60}")
        print(f"  API ID       : {api_id}")
        print(f"  Invoke URL   : {invoke_url}")
        print(f"{'='*60}")
        return {
            "api_id":       api_id,
            "api_endpoint": api_endpoint,
            "invoke_url":   invoke_url,
        }

    # ── Create HTTP API ───────────────────────────────────────────────────────
    print("\n  Creating HTTP API ...")
    api_response = apigw.create_api(
        Name=api_name,
        ProtocolType="HTTP",
        Description="Fraud detection scoring endpoint",
    )
    api_id       = api_response["ApiId"]
    api_endpoint = api_response["ApiEndpoint"]
    print(f"  API created: {api_id}")

    # ── Create Lambda proxy integration ──────────────────────────────────────
    # PayloadFormatVersion "2.0" is the HTTP API default — simpler event format.
    # But Lambda handler.py is written to handle both v1 and v2 format
    # (body is a JSON string in both).
    print("  Creating Lambda integration ...")
    integration = apigw.create_integration(
        ApiId=api_id,
        IntegrationType="AWS_PROXY",
        IntegrationUri=function_arn,
        PayloadFormatVersion="2.0",
        TimeoutInMillis=29000,   # 1 s under Lambda's 30 s limit
    )
    integration_id = integration["IntegrationId"]

    # ── Create POST /score route ──────────────────────────────────────────────
    print("  Creating POST /score route ...")
    apigw.create_route(
        ApiId=api_id,
        RouteKey="POST /score",
        Target=f"integrations/{integration_id}",
    )

    # ── Create GET /health route ──────────────────────────────────────────────
    print("  Creating GET /health route ...")
    apigw.create_route(
        ApiId=api_id,
        RouteKey="GET /health",
        Target=f"integrations/{integration_id}",
    )

    # ── Create $default stage with auto-deploy ────────────────────────────────
    print("  Creating $default stage ...")
    apigw.create_stage(
        ApiId=api_id,
        StageName="$default",
        AutoDeploy=True,
    )

    # ── Grant API Gateway permission to invoke Lambda ─────────────────────────
    # Without this the API returns 500 with "Internal server error"
    function_name = function_arn.split(":")[-1]
    account_id    = function_arn.split(":")[4]

    print("  Granting invoke permission to API Gateway ...")
    for stmt_id, route in [
        ("AllowAPIGatewayInvoke", "score"),
        ("health-check-permission", "health"),
    ]:
        source_arn = f"arn:aws:execute-api:{region}:{account_id}:{api_id}/*/*/{route}"
        # Remove stale permission (different API ID) then re-add with current ID
        try:
            lmb.remove_permission(FunctionName=function_name, StatementId=stmt_id)
        except ClientError:
            pass  # didn't exist — that's fine
        lmb.add_permission(
            FunctionName=function_name,
            StatementId=stmt_id,
            Action="lambda:InvokeFunction",
            Principal="apigateway.amazonaws.com",
            SourceArn=source_arn,
        )

    invoke_url = f"{api_endpoint}/score"

    print(f"\n{'='*60}")
    print(f"  API Gateway Ready")
    print(f"{'='*60}")
    print(f"  API ID       : {api_id}")
    print(f"  API endpoint : {api_endpoint}")
    print(f"  Invoke URL   : {invoke_url}")
    print(f"\n  Routes:")
    print(f"    POST {invoke_url}")
    print(f"    GET  {api_endpoint}/health")
    print(f"{'='*60}")

    return {
        "api_id":       api_id,
        "api_endpoint": api_endpoint,
        "invoke_url":   invoke_url,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create HTTP API Gateway for the fraud-detector Lambda."
    )
    parser.add_argument("--function-arn", required=True, help="Lambda function ARN")
    args = parser.parse_args()

    result = create_api_gateway(function_arn=args.function_arn)
    sys.exit(0 if result["invoke_url"] else 1)
