"""
batch_predict.py — Phase 6: Batch Inference

Scores all transactions in a CSV file and writes results to an output CSV.
Loads all model artifacts once before processing — not once per row.

Usage:
    python src/batch_predict.py \\
        --input  data/raw/creditcard.csv \\
        --output data/processed/batch_predictions.csv

    # Score a small sample:
    python src/batch_predict.py \\
        --input  data/processed/test.csv \\
        --output data/processed/test_scored.csv
"""

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from predict import load_artifacts, validate_transaction, preprocess_transaction, score_transaction
import config

REQUIRED_FEATURE_COLS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)


def batch_predict(input_path: Path, output_path: Path) -> None:
    """
    Score every transaction in input_path and write enriched results to output_path.

    Adds columns: fraud_probability, is_fraud, risk_level,
                  threshold_used, model_version, scored_at.

    Skips rows that fail validation (prints a warning per skipped row).

    Args:
        input_path:  Path to input CSV containing transaction features.
        output_path: Path for the output CSV with scoring columns appended.
    """
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        sys.exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Batch Inference")
    print(f"  Input  : {input_path}")
    print(f"  Output : {output_path}")
    print(f"{'='*60}")

    # ── Load artifacts once ───────────────────────────────────────────────────
    print("\nLoading artifacts ...")
    artifacts = load_artifacts()

    # ── Read input ────────────────────────────────────────────────────────────
    df = pd.read_csv(input_path)
    # Drop Class column if present (ground truth — not a feature)
    if "Class" in df.columns:
        df = df.drop(columns=["Class"])

    total_rows    = len(df)
    skipped_rows  = 0
    results       = []
    scored_at     = datetime.now(timezone.utc).isoformat()

    print(f"Processing {total_rows:,} rows ...")
    t0 = time.perf_counter()

    for idx, row in df.iterrows():
        txn = row.to_dict()

        try:
            validate_transaction(txn)
            features = preprocess_transaction(txn, artifacts)
            result   = score_transaction(features, artifacts)
            result["scored_at"] = scored_at
            results.append(result)

        except ValueError as e:
            print(f"  WARNING: Row {idx} skipped — {e}")
            skipped_rows += 1
            results.append({
                "fraud_probability": None,
                "is_fraud":          None,
                "risk_level":        "SKIPPED",
                "threshold_used":    artifacts["threshold"],
                "model_version":     artifacts["model_version"],
                "scored_at":         scored_at,
            })

        # Progress every 10k rows
        if (idx + 1) % 10_000 == 0:
            elapsed = time.perf_counter() - t0
            rate    = (idx + 1) / elapsed
            print(f"  {idx+1:>7,} / {total_rows:,} rows  ({rate:.0f} rows/sec)")

    elapsed_total = time.perf_counter() - t0

    # ── Attach results to original DataFrame ──────────────────────────────────
    results_df = pd.DataFrame(results)
    output_df  = pd.concat(
        [df.reset_index(drop=True), results_df.reset_index(drop=True)],
        axis=1,
    )
    output_df.to_csv(output_path, index=False)

    # ── Summary ───────────────────────────────────────────────────────────────
    scored_rows   = total_rows - skipped_rows
    flagged       = results_df["is_fraud"].sum()
    avg_prob      = results_df["fraud_probability"].mean()
    rows_per_sec  = scored_rows / elapsed_total if elapsed_total > 0 else 0

    print(f"\n{'='*60}")
    print(f"  Batch Inference Complete")
    print(f"{'='*60}")
    print(f"  Total rows        : {total_rows:,}")
    print(f"  Rows scored       : {scored_rows:,}")
    print(f"  Rows skipped      : {skipped_rows:,}")
    print(f"  Flagged as fraud  : {int(flagged) if flagged == flagged else 0:,}")
    print(f"  Flagged as normal : {int(scored_rows - flagged) if flagged == flagged else scored_rows:,}")
    print(f"  Avg fraud prob    : {avg_prob:.6f}" if avg_prob == avg_prob else "  Avg fraud prob    : N/A")
    print(f"  Processing time   : {elapsed_total:.2f}s  ({rows_per_sec:.0f} rows/sec)")
    print(f"  Output written to : {output_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Batch-score credit card transactions for fraud.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input", required=True, type=Path,
        help="Path to input CSV (must contain Time, Amount, V1–V28 columns).",
    )
    parser.add_argument(
        "--output", required=True, type=Path,
        help="Path for output CSV with scoring columns appended.",
    )
    args = parser.parse_args()
    batch_predict(args.input, args.output)
