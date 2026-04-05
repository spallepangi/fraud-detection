"""
create_sns.py — Phase 7: Create SNS Topic and Email Subscription

Creates the fraud-alerts SNS topic and subscribes an email address.

IMPORTANT — Double opt-in:
    AWS will send a confirmation email to the address you provide.
    You MUST click "Confirm subscription" in that email before alerts
    will be delivered.  This is an AWS requirement, not a bug.

Run:
    python infrastructure/create_sns.py

Idempotent: safe to run multiple times — reuses existing topic if found.
"""

import sys
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

# Email address for fraud alert notifications
ALERT_EMAIL = "santhoshk8140@gmail.com"


def create_sns_topic(
    topic_name: str = config.SNS_TOPIC_NAME,
    email: str = ALERT_EMAIL,
    region: str = config.AWS_REGION,
) -> dict:
    """
    Create the SNS topic and subscribe an email address.

    CreateTopic is idempotent — if a topic with this name already exists,
    AWS returns the existing ARN without creating a duplicate.

    Args:
        topic_name : Name of the SNS topic.
        email      : Email address to subscribe for fraud alerts.
        region     : AWS region.

    Returns:
        Dict with: topic_arn, subscription_arn, email.
    """
    sns = boto3.client("sns", region_name=region)

    print(f"\n{'='*60}")
    print(f"  Create SNS Topic")
    print(f"{'='*60}")
    print(f"  Topic  : {topic_name}")
    print(f"  Email  : {email}")
    print(f"  Region : {region}")

    # ── Create topic (idempotent) ─────────────────────────────────────────────
    response  = sns.create_topic(Name=topic_name)
    topic_arn = response["TopicArn"]
    print(f"\n  Topic ARN: {topic_arn}")

    # ── Subscribe email ───────────────────────────────────────────────────────
    # Subscribe always creates a new pending subscription if one doesn't exist.
    # If already confirmed it will return the existing subscription ARN.
    sub_response = sns.subscribe(
        TopicArn=topic_arn,
        Protocol="email",
        Endpoint=email,
        ReturnSubscriptionArn=True,
    )
    subscription_arn = sub_response["SubscriptionArn"]

    print(f"\n{'='*60}")
    print(f"  SNS Topic Ready")
    print(f"{'='*60}")
    print(f"  Topic ARN        : {topic_arn}")
    print(f"  Subscription ARN : {subscription_arn}")
    print(f"\n  *** ACTION REQUIRED ***")
    print(f"  AWS sent a confirmation email to: {email}")
    print(f"  Open it and click 'Confirm subscription' before")
    print(f"  fraud alerts will be delivered.")
    print(f"{'='*60}")

    return {
        "topic_arn":        topic_arn,
        "subscription_arn": subscription_arn,
        "email":            email,
    }


if __name__ == "__main__":
    result = create_sns_topic()
    sys.exit(0 if result["topic_arn"] else 1)
