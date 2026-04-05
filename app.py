"""
app.py — Streamlit dashboard for the Fraud Detection system.

Displays live KPIs from DynamoDB + CloudWatch, lets users score
transactions interactively via the live API, and visualises model
performance from stored evaluation results.

Run:
    streamlit run app.py
"""

import json
import sys
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import boto3
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

# ── Page config ───────────────────────────────────────────────────────────────
# NOTE: Streamlit Cloud deployment uses st.secrets for AWS credentials.
# Locally, boto3 falls back to ~/.aws/credentials or environment variables.
# See .streamlit/secrets.toml.example for the required secret keys.
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────────────
REGION = config.AWS_REGION

# Endpoint: Streamlit Cloud reads from secrets; local dev reads from endpoint.txt
_endpoint_file = PROJECT_ROOT / "endpoint.txt"
ENDPOINT = (
    st.secrets["api"]["endpoint"]
    if ("api" in st.secrets and "endpoint" in st.secrets.get("api", {}))
    else _endpoint_file.read_text().strip()
)

BASELINE_FRAUD_RATE = 492 / 284_807  # 0.1727%

RISK_COLORS = {"LOW": "#22c55e", "MEDIUM": "#f59e0b", "HIGH": "#ef4444"}

# ── AWS clients (cached) ──────────────────────────────────────────────────────
@st.cache_resource
def get_aws_clients():
    # Use Streamlit secrets when deployed on Streamlit Cloud;
    # fall back to the default boto3 credential chain locally.
    if "aws" in st.secrets:
        session = boto3.Session(
            aws_access_key_id=st.secrets["aws"]["access_key_id"],
            aws_secret_access_key=st.secrets["aws"]["secret_access_key"],
            region_name=REGION,
        )
    else:
        session = boto3.Session(region_name=REGION)

    ddb = session.resource("dynamodb")
    cw  = session.client("cloudwatch")
    return ddb.Table(config.DYNAMODB_TABLE), cw


# ── Data loaders ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=30)
def load_transactions() -> pd.DataFrame:
    table, _ = get_aws_clients()
    items = []
    resp = table.scan()
    items.extend(resp["Items"])
    while "LastEvaluatedKey" in resp:
        resp = table.scan(ExclusiveStartKey=resp["LastEvaluatedKey"])
        items.extend(resp["Items"])

    if not items:
        return pd.DataFrame()

    df = pd.DataFrame(items)
    for col in ["fraud_probability", "amount", "threshold_used", "time_seconds"]:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: float(x) if isinstance(x, Decimal) else x)
    for col in ["is_fraud"]:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: int(float(x)) if isinstance(x, Decimal) else int(x))

    df["scored_at"] = pd.to_datetime(df["scored_at"], utc=True)
    df = df.sort_values("scored_at", ascending=False).reset_index(drop=True)
    return df


@st.cache_data(ttl=60)
def load_cloudwatch_metrics(hours: int = 24):
    _, cw = get_aws_clients()
    now   = datetime.now(timezone.utc)
    start = now - timedelta(hours=hours)

    def _get(metric_name, stat="Sum", period=3600):
        resp = cw.get_metric_statistics(
            Namespace="FraudDetection",
            MetricName=metric_name,
            StartTime=start,
            EndTime=now,
            Period=period,
            Statistics=[stat],
        )
        pts = sorted(resp["Datapoints"], key=lambda d: d["Timestamp"])
        return pd.DataFrame(
            [{"timestamp": d["Timestamp"], "value": d[stat]} for d in pts]
        )

    scored   = _get("total_scored")
    flagged  = _get("fraud_flagged")
    latency  = _get("inference_latency_ms", stat="Average")
    return scored, flagged, latency


@st.cache_data(ttl=300)
def load_lambda_metrics(hours: int = 24):
    _, cw = get_aws_clients()
    now   = datetime.now(timezone.utc)
    start = now - timedelta(hours=hours)

    def _get(metric_name, stat="Sum", period=3600):
        resp = cw.get_metric_statistics(
            Namespace="AWS/Lambda",
            MetricName=metric_name,
            Dimensions=[{"Name": "FunctionName", "Value": config.LAMBDA_FUNCTION_NAME}],
            StartTime=start,
            EndTime=now,
            Period=period,
            Statistics=[stat],
        )
        pts = sorted(resp["Datapoints"], key=lambda d: d["Timestamp"])
        return pd.DataFrame(
            [{"timestamp": d["Timestamp"], "value": d[stat]} for d in pts]
        )

    invocations = _get("Invocations")
    errors      = _get("Errors")
    duration    = _get("Duration", stat="Average")
    return invocations, errors, duration


@st.cache_data(ttl=300)
def load_eval_results():
    s3 = boto3.client("s3", region_name=REGION)
    try:
        obj = s3.get_object(Bucket=config.S3_BUCKET, Key="models/evaluation_results.json")
        return json.loads(obj["Body"].read())
    except Exception:
        return {}


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🛡️ Fraud Detection")
    st.caption("End-to-end ML system · AWS · XGBoost")
    st.divider()

    page = st.radio(
        "Navigation",
        ["📊 Overview", "🔍 Score Transaction", "📈 Model Performance", "🔔 Monitoring"],
        label_visibility="collapsed",
    )
    st.divider()

    if st.button("🔄 Refresh data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.caption(f"Region: `{REGION}`")
    st.caption(f"Table: `{config.DYNAMODB_TABLE}`")
    st.caption(f"Threshold: `{config.FRAUD_THRESHOLD}`")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Overview
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.title("📊 Live System Overview")
    st.caption("Data refreshes every 30 seconds · Source: DynamoDB + CloudWatch")

    df = load_transactions()

    # ── KPI row ───────────────────────────────────────────────────────────────
    if df.empty:
        st.warning("No transactions found in DynamoDB.")
        st.stop()

    total       = len(df)
    fraud_total = int(df["is_fraud"].sum())
    fraud_rate  = fraud_total / total * 100
    avg_prob    = df["fraud_probability"].mean() * 100
    today       = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    today_count = int((df["scored_at"].dt.strftime("%Y-%m-%d") == today).sum())
    medium_high = int((df["risk_level"].isin(["MEDIUM", "HIGH"])).sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Scored",         f"{total:,}")
    k2.metric("Fraud Flagged",        f"{fraud_total}",
              delta=f"{fraud_rate:.2f}% rate",
              delta_color="inverse" if fraud_rate > 1 else "off")
    k3.metric("Avg Fraud Probability", f"{avg_prob:.1f}%")
    k4.metric("Scored Today",         f"{today_count}")
    k5.metric("Medium/High Risk",     f"{medium_high}",
              delta=f"{medium_high/total*100:.1f}% of total",
              delta_color="inverse" if medium_high/total > 0.2 else "off")

    st.divider()

    # ── Row 1: time series + risk breakdown ───────────────────────────────────
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("Transactions Over Time")
        ts = (
            df.set_index("scored_at")
              .resample("1h")
              .agg(total=("transaction_id", "count"), fraud=("is_fraud", "sum"))
              .reset_index()
        )
        fig = go.Figure()
        fig.add_bar(x=ts["scored_at"], y=ts["total"], name="Total",
                    marker_color="#3b82f6", opacity=0.6)
        fig.add_bar(x=ts["scored_at"], y=ts["fraud"], name="Fraud",
                    marker_color="#ef4444")
        fig.update_layout(
            barmode="overlay",
            xaxis_title="Time (UTC)",
            yaxis_title="Count",
            height=300,
            margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Risk Distribution")
        risk_counts = df["risk_level"].value_counts().reset_index()
        risk_counts.columns = ["risk_level", "count"]
        colors = [RISK_COLORS.get(r, "#94a3b8") for r in risk_counts["risk_level"]]
        fig2 = go.Figure(go.Pie(
            labels=risk_counts["risk_level"],
            values=risk_counts["count"],
            marker_colors=colors,
            hole=0.55,
            textinfo="label+percent",
        ))
        fig2.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0),
                           showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    # ── Row 2: probability distribution + amount vs prob scatter ─────────────
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Fraud Probability Distribution")
        fig3 = px.histogram(
            df, x="fraud_probability", nbins=40,
            color="risk_level",
            color_discrete_map=RISK_COLORS,
            labels={"fraud_probability": "Fraud Probability", "count": "Transactions"},
        )
        fig3.add_vline(x=config.FRAUD_THRESHOLD, line_dash="dash",
                       line_color="red", annotation_text=f"Threshold {config.FRAUD_THRESHOLD}",
                       annotation_position="top right")
        fig3.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0),
                           showlegend=True,
                           legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig3, use_container_width=True)

    with col_b:
        st.subheader("Amount vs Fraud Probability")
        fig4 = px.scatter(
            df, x="amount", y="fraud_probability",
            color="risk_level",
            color_discrete_map=RISK_COLORS,
            hover_data=["transaction_id", "scored_at"],
            labels={"amount": "Transaction Amount ($)", "fraud_probability": "Fraud Probability"},
            opacity=0.7,
        )
        fig4.add_hline(y=config.FRAUD_THRESHOLD, line_dash="dash",
                       line_color="red", annotation_text="Threshold")
        fig4.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0),
                           legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig4, use_container_width=True)

    # ── Recent transactions table ─────────────────────────────────────────────
    st.subheader("Recent Transactions")
    display_cols = ["transaction_id", "scored_at", "amount", "fraud_probability",
                    "risk_level", "is_fraud", "model_version"]
    display_df = df[display_cols].head(20).copy()
    display_df["scored_at"] = display_df["scored_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
    display_df["fraud_probability"] = display_df["fraud_probability"].map("{:.4f}".format)
    display_df["amount"] = display_df["amount"].map("${:.2f}".format)
    display_df["transaction_id"] = display_df["transaction_id"].str[:8] + "…"

    def _row_style(row):
        if row["is_fraud"] == 1:
            return ["background-color: #fef2f2"] * len(row)
        if row["risk_level"] == "MEDIUM":
            return ["background-color: #fffbeb"] * len(row)
        return [""] * len(row)

    st.dataframe(
        display_df.style.apply(_row_style, axis=1),
        use_container_width=True,
        hide_index=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Score Transaction
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Score Transaction":
    st.title("🔍 Score a Transaction")
    st.caption("Calls the live API Gateway → Lambda → XGBoost pipeline")

    tab_manual, tab_preset = st.tabs(["Manual Input", "Load Preset"])

    with tab_preset:
        st.markdown("Choose a preset transaction to populate the form:")
        preset = st.selectbox("Preset", [
            "Normal transaction (low amount)",
            "Normal transaction (high amount)",
            "Suspicious — high V14 signal",
            "Maximum fraud signal",
        ])
        presets = {
            "Normal transaction (low amount)": {
                "Time": 3600.0, "Amount": 12.50,
                **{f"V{i}": 0.0 for i in range(1, 29)},
            },
            "Normal transaction (high amount)": {
                "Time": 43200.0, "Amount": 450.00,
                **{f"V{i}": 0.0 for i in range(1, 29)},
            },
            "Suspicious — high V14 signal": {
                "Time": 7200.0, "Amount": 99.99,
                **{f"V{i}": 0.0 for i in range(1, 29)},
                "V14": -10.5, "V4": 6.2,
            },
            "Maximum fraud signal": {
                "Time": 86400.0, "Amount": 3500.0,
                **{f"V{i}": 0.0 for i in range(1, 29)},
                "V14": -12.0, "V4": 7.0, "V11": 6.0, "V17": -7.0,
            },
        }
        selected = presets[preset]
        if st.button("Load preset →", type="primary"):
            st.session_state["preset_loaded"] = selected
            st.rerun()

    with tab_manual:
        loaded = st.session_state.get("preset_loaded", {})

        with st.form("score_form"):
            st.markdown("#### Transaction Details")
            c1, c2 = st.columns(2)
            time_val   = c1.number_input("Time (seconds from day start)", value=float(loaded.get("Time", 3600.0)), min_value=0.0)
            amount_val = c2.number_input("Amount ($)", value=float(loaded.get("Amount", 50.0)), min_value=0.01)

            st.markdown("#### PCA Features (V1–V28)")
            st.caption("All features are PCA-anonymised. Most transactions have values near 0. V14 and V4 are the strongest fraud signals.")

            v_vals = {}
            cols = st.columns(7)
            for i in range(1, 29):
                col = cols[(i - 1) % 7]
                v_vals[f"V{i}"] = col.number_input(
                    f"V{i}", value=float(loaded.get(f"V{i}", 0.0)),
                    step=0.1, format="%.2f", label_visibility="visible",
                )

            submitted = st.form_submit_button("▶ Score Transaction", type="primary", use_container_width=True)

        if submitted:
            payload = {"Time": time_val, "Amount": amount_val, **v_vals}
            with st.spinner("Calling live API…"):
                t0 = time.perf_counter()
                try:
                    resp = requests.post(f"{ENDPOINT}/score", json=payload, timeout=30)
                    latency_ms = (time.perf_counter() - t0) * 1000
                    result = resp.json()
                except Exception as exc:
                    st.error(f"Request failed: {exc}")
                    st.stop()

            if resp.status_code != 200:
                st.error(f"API error {resp.status_code}: {result.get('error', result)}")
                st.stop()

            risk  = result.get("risk_level", "LOW")
            prob  = result.get("fraud_probability", 0)
            fraud = result.get("is_fraud", 0)

            # Result banner
            if fraud == 1:
                st.error(f"🚨 **FRAUD DETECTED** — Probability: {prob:.4f}  |  Risk: {risk}")
            elif risk == "MEDIUM":
                st.warning(f"⚠️ **MEDIUM RISK** — Probability: {prob:.4f}  |  Risk: {risk}")
            else:
                st.success(f"✅ **LEGITIMATE** — Probability: {prob:.4f}  |  Risk: {risk}")

            # Detail columns
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Fraud Probability", f"{prob*100:.2f}%")
            d2.metric("Decision",          "FRAUD" if fraud else "LEGITIMATE")
            d3.metric("Risk Level",        risk)
            d4.metric("Latency",           f"{latency_ms:.0f} ms")

            # Gauge
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%", "font": {"size": 36}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": RISK_COLORS.get(risk, "#3b82f6")},
                    "steps": [
                        {"range": [0,  50], "color": "#dcfce7"},
                        {"range": [50, 95], "color": "#fef9c3"},
                        {"range": [95, 100], "color": "#fee2e2"},
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 3},
                        "thickness": 0.8,
                        "value": config.FRAUD_THRESHOLD * 100,
                    },
                },
                title={"text": "Fraud Probability Gauge"},
            ))
            fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

            with st.expander("Full API response"):
                st.json(result)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Model Performance
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Performance":
    st.title("📈 Model Performance")

    eval_results = load_eval_results()

    # ── Static quality-gate metrics ───────────────────────────────────────────
    st.subheader("Quality Gate Results")
    metrics = {
        "Precision":  (0.8387, 0.80,  True),
        "Recall":     (0.7324, 0.70,  True),
        "F1 Score":   (0.7820, None,  None),
        "ROC-AUC":    (0.9718, 0.95,  True),
        "Threshold":  (0.95,   None,  None),
    }
    cols = st.columns(len(metrics))
    for col, (name, (val, gate, passed)) in zip(cols, metrics.items()):
        delta = f"gate ≥ {gate} ✓" if passed else ("—" if gate is None else f"gate ≥ {gate} ✗")
        delta_color = "normal" if passed else ("off" if gate is None else "inverse")
        col.metric(name, f"{val:.4f}" if isinstance(val, float) else val,
                   delta=delta, delta_color=delta_color)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Confusion Matrix")
        # TP=52, FP=10, FN=19, TN from test set (71 positives, ~42559 negatives)
        tp, fp, fn = 52, 10, 19
        tn = 42559 - fp
        cm = [[tn, fp], [fn, tp]]
        fig_cm = go.Figure(go.Heatmap(
            z=cm,
            x=["Predicted Negative", "Predicted Positive"],
            y=["Actual Negative", "Actual Positive"],
            text=[[f"TN\n{tn:,}", f"FP\n{fp}"], [f"FN\n{fn}", f"TP\n{tp}"]],
            texttemplate="%{text}",
            colorscale=[[0, "#f0fdf4"], [0.5, "#bbf7d0"], [1, "#166534"]],
            showscale=False,
        ))
        fig_cm.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_cm, use_container_width=True)

    with col2:
        st.subheader("Precision · Recall · F1")
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
        # Approximate curve from evaluation phase data
        precisions = [0.45, 0.52, 0.61, 0.70, 0.76, 0.81, 0.83, 0.84, 0.90]
        recalls    = [0.95, 0.92, 0.88, 0.84, 0.80, 0.76, 0.74, 0.73, 0.55]
        f1s        = [2*p*r/(p+r) for p, r in zip(precisions, recalls)]

        fig_pr = go.Figure()
        fig_pr.add_scatter(x=thresholds, y=precisions, name="Precision",
                           line=dict(color="#3b82f6", width=2), mode="lines+markers")
        fig_pr.add_scatter(x=thresholds, y=recalls, name="Recall",
                           line=dict(color="#f59e0b", width=2), mode="lines+markers")
        fig_pr.add_scatter(x=thresholds, y=f1s, name="F1",
                           line=dict(color="#8b5cf6", width=2), mode="lines+markers")
        fig_pr.add_vline(x=config.FRAUD_THRESHOLD, line_dash="dash",
                         line_color="red", annotation_text="Current threshold",
                         annotation_position="top left")
        fig_pr.update_layout(
            xaxis_title="Threshold", yaxis_title="Score",
            yaxis_range=[0, 1], height=320,
            margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    # ── Feature importance ─────────────────────────────────────────────────────
    st.subheader("Top Feature Importances (XGBoost)")
    features = {
        "V14": 0.312, "V4": 0.148, "V11": 0.091, "V17": 0.078,
        "V12": 0.062, "V10": 0.054, "V3":  0.047, "Amount": 0.043,
        "V7":  0.038, "V16": 0.032,
    }
    fi_df = pd.DataFrame(features.items(), columns=["Feature", "Importance"]).sort_values("Importance")
    colors = ["#ef4444" if f in ("V14", "V4", "V11", "V17") else "#3b82f6" for f in fi_df["Feature"]]
    fig_fi = go.Figure(go.Bar(
        x=fi_df["Importance"], y=fi_df["Feature"],
        orientation="h",
        marker_color=colors,
    ))
    fig_fi.update_layout(
        xaxis_title="Importance (gain)", height=320,
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig_fi, use_container_width=True)
    st.caption("Red bars = top fraud signals identified in EDA (Phase 2). V14 dominates with 31% of total gain.")

    # ── Live vs baseline ──────────────────────────────────────────────────────
    st.subheader("Live Fraud Rate vs Baseline")
    df = load_transactions()
    if not df.empty:
        live_rate = df["is_fraud"].mean() * 100
        baseline  = BASELINE_FRAUD_RATE * 100
        fig_rates = go.Figure(go.Bar(
            x=["Baseline (2013 dataset)", "Live API (current)"],
            y=[baseline, live_rate],
            marker_color=["#3b82f6", "#22c55e" if live_rate < baseline * 5 else "#ef4444"],
            text=[f"{baseline:.4f}%", f"{live_rate:.4f}%"],
            textposition="outside",
        ))
        fig_rates.update_layout(
            yaxis_title="Fraud Rate (%)", height=280,
            margin=dict(l=0, r=0, t=20, b=0),
            yaxis_range=[0, max(baseline, live_rate) * 1.5 + 0.001],
        )
        st.plotly_chart(fig_rates, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Monitoring
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔔 Monitoring":
    st.title("🔔 System Monitoring")
    st.caption("CloudWatch + Lambda metrics · Last 24 hours")

    hours = st.slider("Lookback window (hours)", 1, 72, 24)

    # ── Alarm status ──────────────────────────────────────────────────────────
    st.subheader("CloudWatch Alarm Status")
    _, cw = get_aws_clients()
    alarm_names = [
        "fraud-detector-high-error-rate",
        "fraud-detector-high-latency",
        "fraud-detector-no-invocations",
        "fraud-detector-high-fraud-rate",
    ]
    alarm_resp = cw.describe_alarms(AlarmNames=alarm_names)
    alarm_map  = {a["AlarmName"]: a["StateValue"] for a in alarm_resp.get("MetricAlarms", [])}

    alarm_cols = st.columns(len(alarm_names))
    icons = {"OK": "✅", "ALARM": "🚨", "INSUFFICIENT_DATA": "⚠️"}
    for col, name in zip(alarm_cols, alarm_names):
        state = alarm_map.get(name, "UNKNOWN")
        label = name.replace("fraud-detector-", "").replace("-", " ").title()
        col.metric(label, f"{icons.get(state, '?')} {state}")

    st.divider()

    # ── Custom metrics ────────────────────────────────────────────────────────
    st.subheader("FraudDetection Custom Metrics")
    scored_df, flagged_df, latency_df = load_cloudwatch_metrics(hours)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Transactions Scored vs Fraud Flagged** (per hour)")
        if scored_df.empty:
            st.info("No custom metrics yet in this window.")
        else:
            fig_cw = go.Figure()
            fig_cw.add_bar(x=scored_df["timestamp"], y=scored_df["value"],
                           name="Scored", marker_color="#3b82f6", opacity=0.7)
            if not flagged_df.empty:
                fig_cw.add_bar(x=flagged_df["timestamp"], y=flagged_df["value"],
                               name="Flagged", marker_color="#ef4444")
            fig_cw.update_layout(barmode="group", height=280,
                                 margin=dict(l=0, r=0, t=10, b=0),
                                 legend=dict(orientation="h", yanchor="bottom", y=1.02))
            st.plotly_chart(fig_cw, use_container_width=True)

    with c2:
        st.markdown("**Avg Inference Latency (ms)**")
        if latency_df.empty:
            st.info("No latency metrics yet in this window.")
        else:
            fig_lat = px.line(latency_df, x="timestamp", y="value",
                              labels={"value": "Latency (ms)", "timestamp": "Time (UTC)"})
            fig_lat.add_hline(y=2000, line_dash="dash", line_color="orange",
                              annotation_text="2 s warm threshold")
            fig_lat.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_lat, use_container_width=True)

    # ── Lambda metrics ────────────────────────────────────────────────────────
    st.subheader("Lambda Invocations & Errors")
    inv_df, err_df, dur_df = load_lambda_metrics(hours)

    lc1, lc2 = st.columns(2)
    with lc1:
        st.markdown("**Invocations vs Errors** (per hour)")
        if inv_df.empty:
            st.info("No Lambda invocation data in this window.")
        else:
            fig_inv = go.Figure()
            fig_inv.add_bar(x=inv_df["timestamp"], y=inv_df["value"],
                            name="Invocations", marker_color="#6366f1", opacity=0.7)
            if not err_df.empty:
                fig_inv.add_bar(x=err_df["timestamp"], y=err_df["value"],
                                name="Errors", marker_color="#ef4444")
            fig_inv.update_layout(barmode="overlay", height=280,
                                  margin=dict(l=0, r=0, t=10, b=0),
                                  legend=dict(orientation="h", yanchor="bottom", y=1.02))
            st.plotly_chart(fig_inv, use_container_width=True)

    with lc2:
        st.markdown("**Lambda Duration (ms)**")
        if dur_df.empty:
            st.info("No Lambda duration data in this window.")
        else:
            fig_dur = px.area(dur_df, x="timestamp", y="value",
                              labels={"value": "Avg Duration (ms)", "timestamp": "Time (UTC)"},
                              color_discrete_sequence=["#6366f1"])
            fig_dur.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_dur, use_container_width=True)

    # ── Drift indicator ───────────────────────────────────────────────────────
    st.subheader("Model Drift Indicator")
    df = load_transactions()
    if not df.empty:
        live_rate = df["is_fraud"].mean()
        ratio     = live_rate / BASELINE_FRAUD_RATE if live_rate > 0 else 0.0
        status    = "OK" if ratio < 5 else ("WARNING" if ratio < 10 else "CRITICAL")
        colors_dr = {"OK": "normal", "WARNING": "inverse", "CRITICAL": "inverse"}

        dr1, dr2, dr3, dr4 = st.columns(4)
        dr1.metric("Baseline Fraud Rate", f"{BASELINE_FRAUD_RATE*100:.4f}%")
        dr2.metric("Observed Fraud Rate", f"{live_rate*100:.4f}%")
        dr3.metric("Ratio vs Baseline",   f"{ratio:.2f}×")
        dr4.metric("Drift Status",        status,
                   delta="5× = WARNING · 10× = CRITICAL",
                   delta_color=colors_dr[status])

        # Hourly fraud rate sparkline
        hourly = (
            df.set_index("scored_at")
              .resample("1h")
              .agg(total=("transaction_id", "count"), fraud=("is_fraud", "sum"))
              .reset_index()
        )
        hourly["fraud_rate"] = (hourly["fraud"] / hourly["total"].clip(lower=1)) * 100

        fig_drift = px.line(
            hourly, x="scored_at", y="fraud_rate",
            labels={"fraud_rate": "Fraud Rate (%)", "scored_at": "Time (UTC)"},
        )
        fig_drift.add_hline(y=BASELINE_FRAUD_RATE * 100, line_dash="dash",
                            line_color="grey", annotation_text="Baseline")
        fig_drift.add_hline(y=BASELINE_FRAUD_RATE * 500, line_dash="dot",
                            line_color="orange", annotation_text="5× Warning")
        fig_drift.update_layout(height=250, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_drift, use_container_width=True)
