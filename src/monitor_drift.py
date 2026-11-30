"""Data drift monitoring module for production NYC Taxi inference tracking.

Compares production inference logs against baseline training data using:
- Kolmogorov-Smirnov (KS) two-sample statistical test for numeric features
- Chi-square homogeneity test for categorical features
Generates structured JSON metrics, an HTML dashboard, and Markdown incident alerts.
"""
from pathlib import Path
import argparse
import datetime
import json
import os
import sys
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    clean_categorical_series,
)

REFERENCE_DATA_PATH = Path("data/processed/X_train.csv")
INFERENCE_LOG_PATH = Path("data/monitoring/inference_logs.csv")
REPORTS_DIR = Path("reports")
DRIFT_JSON_PATH = REPORTS_DIR / "drift_report.json"
DRIFT_HTML_PATH = REPORTS_DIR / "drift_report.html"
DRIFT_ALERT_MD_PATH = REPORTS_DIR / "drift_alert.md"

LOG_COLUMNS = ["timestamp"] + FEATURES + ["predicted_duration_minutes"]


def load_inference_logs(log_path: Path = INFERENCE_LOG_PATH) -> pd.DataFrame:
    """Robustly load production inference logs with schema enforcement and error recovery."""
    if not log_path.exists() or log_path.stat().st_size == 0:
        return pd.DataFrame(columns=LOG_COLUMNS)

    try:
        df = pd.read_csv(log_path)
    except Exception:
        try:
            df = pd.read_csv(log_path, on_bad_lines="skip")
        except Exception:
            return pd.DataFrame(columns=LOG_COLUMNS)

    for col in LOG_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    return df


def log_inference(
    input_df: pd.DataFrame,
    prediction: float,
    log_path: Path = INFERENCE_LOG_PATH,
):
    """Append a single inference payload to the monitoring log with strict schema consistency."""
    log_path.parent.mkdir(parents=True, exist_ok=True)

    row = input_df.iloc[0]
    row_data = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    for col in NUMERIC_FEATURES:
        val = row[col]
        row_data[col] = float(val) if pd.notna(val) else np.nan
    for col in CATEGORICAL_FEATURES:
        row_data[col] = str(row[col]) if pd.notna(row[col]) else "missing"
    row_data["predicted_duration_minutes"] = float(prediction)

    df_row = pd.DataFrame([row_data], columns=LOG_COLUMNS)
    header = not log_path.exists() or log_path.stat().st_size == 0
    df_row.to_csv(log_path, mode="a", index=False, header=header)


def generate_sample_inferences(
    n_samples: int = 200,
    drift: bool = False,
    log_path: Path = INFERENCE_LOG_PATH,
) -> pd.DataFrame:
    """Generate synthetic inference logs adhering to the exact canonical schema."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(42)

    if not drift and REFERENCE_DATA_PATH.exists():
        ref_df = pd.read_csv(REFERENCE_DATA_PATH)
        sample = ref_df.sample(
            n=min(n_samples, len(ref_df)),
            replace=len(ref_df) < n_samples,
            random_state=42,
        ).reset_index(drop=True)
        passenger_count = pd.to_numeric(sample["passenger_count"], errors="coerce").fillna(1.0).to_numpy()
        trip_distance = pd.to_numeric(sample["trip_distance"], errors="coerce").fillna(2.5).to_numpy()
        pickup_hour = pd.to_numeric(sample["pickup_hour"], errors="coerce").fillna(12).astype(int).to_numpy()
        is_weekend = pd.to_numeric(sample["is_weekend"], errors="coerce").fillna(0).astype(int).to_numpy()
        vendor_id = clean_categorical_series(sample["vendor_id"]).to_numpy()
        ratecode_id = clean_categorical_series(sample["ratecode_id"]).to_numpy()
        store_and_fwd_flag = clean_categorical_series(sample["store_and_fwd_flag"]).to_numpy()
        pu_location_id = clean_categorical_series(sample["pu_location_id"]).to_numpy()
        do_location_id = clean_categorical_series(sample["do_location_id"]).to_numpy()
        time_period = clean_categorical_series(sample["time_period"]).to_numpy()
    elif drift:
        # Shifted airport / long-haul late-night weekend traffic
        passenger_count = rng.choice([3.0, 4.0, 5.0, 6.0], size=n_samples)
        trip_distance = np.clip(rng.normal(18.5, 4.0, n_samples), 5.0, 45.0).round(2)
        pickup_hour = rng.choice([20, 21, 22, 23], size=n_samples)
        is_weekend = rng.choice([1], size=n_samples)
        vendor_id = rng.choice(["1"], size=n_samples)
        ratecode_id = rng.choice(["2", "3"], size=n_samples)
        store_and_fwd_flag = rng.choice(["Y"], size=n_samples)
        pu_location_id = rng.choice(["132", "138"], size=n_samples)
        do_location_id = rng.choice(["1", "265"], size=n_samples)
        time_period = np.array(["evening"] * n_samples)
    else:
        passenger_count = rng.choice([1.0, 2.0, 3.0], size=n_samples, p=[0.75, 0.18, 0.07])
        trip_distance = np.clip(rng.exponential(2.8, n_samples), 0.2, 25.0).round(2)
        pickup_hour = rng.randint(6, 22, size=n_samples)
        is_weekend = rng.choice([0, 1], size=n_samples, p=[0.72, 0.28])
        vendor_id = rng.choice(["1", "2"], size=n_samples, p=[0.25, 0.75])
        ratecode_id = rng.choice(["1", "2"], size=n_samples, p=[0.95, 0.05])
        store_and_fwd_flag = rng.choice(["N", "Y"], size=n_samples, p=[0.99, 0.01])
        pu_location_id = rng.choice(["161", "237", "236", "132", "186"], size=n_samples)
        do_location_id = rng.choice(["237", "236", "161", "170", "141"], size=n_samples)
        time_period = np.where(
            pickup_hour <= 5, "night",
            np.where(pickup_hour <= 11, "morning", np.where(pickup_hour <= 17, "afternoon", "evening")),
        )

    predicted_duration = np.clip(
        3.5 + 3.1 * trip_distance + rng.normal(0.0, 2.0, n_samples), 1.0, 175.0
    ).round(2)

    timestamps = [
        (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=i * 5)).isoformat()
        for i in range(n_samples)
    ]

    sample_df = pd.DataFrame({
        "timestamp": timestamps,
        "passenger_count": passenger_count,
        "trip_distance": trip_distance,
        "pickup_hour": pickup_hour,
        "is_weekend": is_weekend,
        "vendor_id": vendor_id,
        "ratecode_id": ratecode_id,
        "store_and_fwd_flag": store_and_fwd_flag,
        "pu_location_id": pu_location_id,
        "do_location_id": do_location_id,
        "time_period": time_period,
        "predicted_duration_minutes": predicted_duration,
    }, columns=LOG_COLUMNS)

    sample_df.to_csv(log_path, mode="w", index=False, header=True)
    print(f"Generated {n_samples} sample inference logs (drift={drift}) at: {log_path}")
    return sample_df


def analyze_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    p_value_threshold: float = 0.05,
    dataset_drift_threshold: float = 0.5,
) -> dict:
    """Run KS tests on numeric features and Chi-square tests on categorical features."""
    features_report = {}
    drifted_count = 0

    for col in NUMERIC_FEATURES:
        if col not in reference_df.columns or col not in current_df.columns:
            continue

        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().values
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().values
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        ks_stat, p_val = ks_2samp(ref_vals, cur_vals)
        is_drift = bool(p_val < p_value_threshold)
        if is_drift:
            drifted_count += 1

        features_report[col] = {
            "feature_type": "numeric",
            "test_type": "ks_2samp",
            "drift_detected": is_drift,
            "p_value": float(p_val),
            "statistic": float(ks_stat),
            "threshold": p_value_threshold,
            "reference_mean": float(np.mean(ref_vals)),
            "reference_std": float(np.std(ref_vals)),
            "current_mean": float(np.mean(cur_vals)),
            "current_std": float(np.std(cur_vals)),
            "mean_shift": float(np.mean(cur_vals) - np.mean(ref_vals)),
            "summary": f"ref={np.mean(ref_vals):.2f} vs prod={np.mean(cur_vals):.2f}",
        }

    for col in CATEGORICAL_FEATURES:
        if col not in reference_df.columns or col not in current_df.columns:
            continue

        ref_series = clean_categorical_series(reference_df[col])
        cur_series = clean_categorical_series(current_df[col])
        if ref_series.empty or cur_series.empty:
            continue

        ref_counts = ref_series.value_counts()
        cur_counts = cur_series.value_counts()
        categories = sorted(set(ref_counts.index) | set(cur_counts.index))

        ref_top = str(ref_counts.index[0])
        cur_top = str(cur_counts.index[0])

        if len(categories) < 2:
            stat, p_val = 0.0, 1.0
        else:
            contingency = np.vstack([
                [ref_counts.get(cat, 0) for cat in categories],
                [cur_counts.get(cat, 0) for cat in categories],
            ])
            # Keep columns where at least one sample exists
            contingency = contingency[:, contingency.sum(axis=0) > 0]
            if contingency.shape[1] < 2:
                stat, p_val = 0.0, 1.0
            else:
                stat, p_val, _, _ = chi2_contingency(contingency)

        is_drift = bool(p_val < p_value_threshold)
        if is_drift:
            drifted_count += 1

        features_report[col] = {
            "feature_type": "categorical",
            "test_type": "chi2",
            "drift_detected": is_drift,
            "p_value": float(p_val),
            "statistic": float(stat),
            "threshold": p_value_threshold,
            "reference_top": ref_top,
            "current_top": cur_top,
            "summary": f"top ref='{ref_top}' vs prod='{cur_top}'",
        }

    total_features = len(features_report)
    drift_share = (drifted_count / total_features) if total_features > 0 else 0.0
    dataset_drift_detected = drift_share >= dataset_drift_threshold

    return {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "reference_samples": len(reference_df),
        "current_samples": len(current_df),
        "total_features": total_features,
        "drifted_features": drifted_count,
        "drift_share_pct": round(drift_share * 100, 2),
        "dataset_drift_detected": dataset_drift_detected,
        "dataset_drift_threshold_pct": round(dataset_drift_threshold * 100, 2),
        "features": features_report,
    }


def render_html_report(report: dict, output_path: Path = DRIFT_HTML_PATH):
    """Render a standalone, modern HTML dashboard for the drift analysis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status_color = "#ef4444" if report["dataset_drift_detected"] else "#10b981"
    status_text = "DRIFT DETECTED" if report["dataset_drift_detected"] else "DISTRIBUTION HEALTHY"

    cards_html = ""
    for feat, data in report["features"].items():
        feat_color = "#ef4444" if data["drift_detected"] else "#10b981"
        feat_status = "DRIFT" if data["drift_detected"] else "PASS"
        if data["feature_type"] == "numeric":
            detail_html = (
                f"<div>Ref Mean: <b style='color: #0f172a;'>{data['reference_mean']:.2f} (&plusmn;{data['reference_std']:.2f})</b></div>"
                f"<div>Prod Mean: <b style='color: #0f172a;'>{data['current_mean']:.2f} (&plusmn;{data['current_std']:.2f})</b></div>"
            )
        else:
            detail_html = (
                f"<div>Ref Top: <b style='color: #0f172a;'>{data['reference_top']}</b></div>"
                f"<div>Prod Top: <b style='color: #0f172a;'>{data['current_top']}</b></div>"
            )

        cards_html += f"""
        <div style="border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-bottom: 12px; background: white;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <strong style="font-size: 16px; color: #1e293b;">{feat} <span style="font-weight: normal; font-size: 12px; color: #64748b;">({data['test_type']})</span></strong>
                <span style="background: {feat_color}; color: white; padding: 3px 10px; border-radius: 12px; font-weight: bold; font-size: 12px;">{feat_status}</span>
            </div>
            <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; font-size: 13px; color: #64748b;">
                <div>p-value: <b style="color: #0f172a;">{data['p_value']:.4f}</b></div>
                <div>Statistic: <b style="color: #0f172a;">{data['statistic']:.4f}</b></div>
                {detail_html}
            </div>
        </div>
        """

    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>NYC Taxi MLOps Data Drift Monitoring</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; margin: 0; padding: 24px; color: #1e293b; }}
        .container {{ max-width: 960px; margin: 0 auto; }}
        .header {{ background: white; padding: 24px; border-radius: 12px; border: 1px solid #e2e8f0; margin-bottom: 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
        .badge {{ display: inline-block; padding: 6px 14px; border-radius: 16px; color: white; font-weight: bold; font-size: 14px; background: {status_color}; }}
        .stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-top: 16px; }}
        .stat-card {{ background: #f1f5f9; padding: 12px; border-radius: 8px; text-align: center; }}
        .stat-num {{ font-size: 20px; font-weight: bold; color: #0f172a; }}
        .stat-label {{ font-size: 12px; color: #64748b; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h1 style="margin: 0 0 6px 0; font-size: 24px;">NYC Taxi Production Data Drift Report</h1>
                    <div style="color: #64748b; font-size: 13px;">Analyzed at: {report['timestamp']}</div>
                </div>
                <div class="badge">{status_text}</div>
            </div>
            <div class="stats">
                <div class="stat-card">
                    <div class="stat-num">{report['reference_samples']}</div>
                    <div class="stat-label">Reference Samples</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">{report['current_samples']}</div>
                    <div class="stat-label">Production Logs</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">{report['drifted_features']} / {report['total_features']}</div>
                    <div class="stat-label">Drifted Features</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">{report['drift_share_pct']}%</div>
                    <div class="stat-label">Drift Share</div>
                </div>
            </div>
        </div>
        <h2 style="font-size: 18px; margin-bottom: 12px;">Feature Drift Tests (KS &amp; Chi-Square)</h2>
        {cards_html}
    </div>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def generate_alert_markdown(report: dict, output_path: Path = DRIFT_ALERT_MD_PATH) -> str:
    """Generate Markdown incident report for GitHub Issues, Slack, or Step Summary."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    drift_header = (
        "**HIGH PRIORITY: PRODUCTION DATA DRIFT DETECTED**"
        if report["dataset_drift_detected"]
        else "**PRODUCTION DATA DISTRIBUTION HEALTHY**"
    )

    rows = []
    for feat, data in report["features"].items():
        status = "**DRIFT**" if data["drift_detected"] else "OK"
        rows.append(
            f"| `{feat}` | `{data['test_type']}` | {status} | `{data['p_value']:.4f}` | "
            f"`{data['statistic']:.4f}` | `{data['summary']}` |"
        )
    table_content = "\n".join(rows)

    action_text = (
        "**Continuous Training Required:** Production feature distributions have deviated significantly from the baseline training distribution. "
        "Triggering automatic pipeline reproduction (`dvc repro`) and quality gate evaluation."
        if report["dataset_drift_detected"]
        else "**No Action Needed:** Production traffic matches the reference baseline distribution within statistical tolerance."
    )

    md = f"""# {drift_header}

### Monitoring Summary
- **Evaluation Timestamp:** `{report['timestamp']}`
- **Drifted Features:** **{report['drifted_features']} of {report['total_features']}** ({report['drift_share_pct']}%)
- **Dataset Drift Threshold:** `{report['dataset_drift_threshold_pct']}%`
- **Reference Training Samples:** `{report['reference_samples']}`
- **Production Inference Samples:** `{report['current_samples']}`

### Statistical Drift Tests (Kolmogorov-Smirnov & Chi-Square)
| Feature | Test | Status | p-value | Statistic | Summary |
|---|---|---|---|---|---|
{table_content}

---
### Action & Continuous Training Status
{action_text}
"""
    output_path.write_text(md, encoding="utf-8")
    return md


def send_drift_alert(report: dict, webhook_url: str = None) -> bool:
    """Send webhook alert to Slack, Discord, or Teams if configured and drift detected."""
    if not report.get("dataset_drift_detected"):
        return False

    target_url = webhook_url or os.getenv("ALERT_WEBHOOK_URL") or os.getenv("SLACK_WEBHOOK_URL")
    if not target_url:
        print("Note: No ALERT_WEBHOOK_URL configured. Markdown alert generated at reports/drift_alert.md.")
        return False

    payload = {
        "text": (
            f"*[NYC Taxi MLOps Alert] Production Data Drift Detected!*\n"
            f"- Drifted Features: {report['drifted_features']}/{report['total_features']} ({report['drift_share_pct']}%)\n"
            f"- Action: Triggering automated continuous retraining pipeline (`dvc repro`)."
        )
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(target_url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"Alert successfully delivered to webhook (HTTP {resp.status}).")
            return True
    except Exception as exc:
        print(f"Warning: Failed to deliver alert to webhook: {exc}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Check production NYC Taxi data drift against baseline training data.")
    parser.add_argument("--reference", type=Path, default=REFERENCE_DATA_PATH, help="Path to reference training CSV.")
    parser.add_argument("--logs", type=Path, default=INFERENCE_LOG_PATH, help="Path to production inference logs CSV.")
    parser.add_argument("--generate-sample-data", action="store_true", help="Generate synthetic inference logs.")
    parser.add_argument("--simulate-drift", action="store_true", help="Simulate drifted traffic for demonstration.")
    parser.add_argument("--fail-on-drift", action="store_true", help="Exit with code 1 if dataset drift is detected.")
    parser.add_argument("--webhook-url", type=str, default=None, help="Optional Slack/Discord webhook URL for alerts.")
    args = parser.parse_args()

    if not args.reference.exists():
        print(f"Error: Reference training data not found at {args.reference}. Run dvc repro first.")
        sys.exit(1)

    ref_df = pd.read_csv(args.reference)

    logs_df = load_inference_logs(args.logs)
    if len(logs_df) < 10 or args.generate_sample_data or args.simulate_drift:
        if args.generate_sample_data or args.simulate_drift:
            logs_df = generate_sample_inferences(n_samples=200, drift=args.simulate_drift, log_path=args.logs)
        else:
            print(f"Inference log file {args.logs} has < 10 entries. Auto-generating sample traffic...")
            logs_df = generate_sample_inferences(n_samples=200, drift=False, log_path=args.logs)

    report = analyze_drift(ref_df, logs_df)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(DRIFT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    render_html_report(report, DRIFT_HTML_PATH)
    generate_alert_markdown(report, DRIFT_ALERT_MD_PATH)

    if report["dataset_drift_detected"]:
        send_drift_alert(report, webhook_url=args.webhook_url)

    print("\n=== Data Drift Monitoring Report ===")
    print(f"Status: {'DRIFT DETECTED' if report['dataset_drift_detected'] else 'DISTRIBUTION HEALTHY'}")
    print(f"Drifted features: {report['drifted_features']} / {report['total_features']} ({report['drift_share_pct']}%)")
    for feat, data in report["features"].items():
        flag = "DRIFT" if data["drift_detected"] else "OK"
        print(f"  - {feat:20s} ({data['test_type']:8s}): [{flag}] p-val={data['p_value']:.4f}, stat={data['statistic']:.4f}")
    print(f"\nSaved JSON report: {DRIFT_JSON_PATH}")
    print(f"Saved HTML report: {DRIFT_HTML_PATH}")
    print(f"Saved Alert Markdown: {DRIFT_ALERT_MD_PATH}")

    if args.fail_on_drift and report["dataset_drift_detected"]:
        print("\nQuality Gate Error: Production data drift exceeds threshold!")
        sys.exit(1)


if __name__ == "__main__":
    main()
