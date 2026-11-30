"""Streamlit serving application for the NYC Taxi Duration Prediction MLOps Pipeline.

Features:
- Live model inference with trip duration estimation.
- Production payload and prediction logging for data drift tracking.
- Interactive model metadata, comparison benchmark, and lineage inspector.
- Real-time data drift monitoring dashboard (KS + Chi-square tests).
"""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

from src.config import FEATURES, prepare_features
from src.monitor_drift import (
    INFERENCE_LOG_PATH,
    REFERENCE_DATA_PATH,
    analyze_drift,
    load_inference_logs,
    log_inference,
)

MODEL_PATH = Path(__file__).parent / "models" / "model.pkl"
SELECTION_PATH = Path(__file__).parent / "reports" / "model_selection.json"
METRICS_PATH = Path(__file__).parent / "reports" / "metrics.json"
COMPARISON_CSV_PATH = Path(__file__).parent / "reports" / "model_comparison.csv"

st.set_page_config(
    page_title="NYC Taxi Duration MLOps Portal",
    page_icon="🚕",
    layout="wide",
)


def _derive_time_period(hour: int) -> str:
    if hour <= 5:
        return "night"
    if hour <= 11:
        return "morning"
    if hour <= 17:
        return "afternoon"
    return "evening"


@st.cache_resource
def load_champion_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_reports():
    selection, metrics = None, None
    if SELECTION_PATH.exists():
        with open(SELECTION_PATH, "r", encoding="utf-8") as f:
            selection = json.load(f)
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return selection, metrics


# -----------------------------------------------------------------------------
# Sidebar: MLOps Model Lineage & System Info
# -----------------------------------------------------------------------------
model = load_champion_model()
selection, metrics = load_reports()

with st.sidebar:
    st.title("🚕 NYC Taxi MLOps")
    st.caption("Automated Champion Model Serving")

    if selection and "champion" in selection:
        champ = selection["champion"]
        crit = champ.get("criteria", {})
        st.subheader("🏆 Active Champion")
        st.info(f"**Model:** {champ.get('display_name', champ.get('model_name'))}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Val R2", f"{crit.get('validation_r2_pct', 0.0):.1f}%")
            st.metric("Latency", f"{crit.get('prediction_time_ms', 0.0):.2f} ms")
        with col_b:
            if metrics:
                st.metric("Test R2", f"{metrics.get('r2', 0.0)*100:.1f}%")
                st.metric("Test RMSE", f"{metrics.get('rmse', 0.0):.2f} min")
            st.metric("Size", f"{crit.get('model_size_mb', 0.0):.3f} MB")

        with st.expander("Selection Rationale"):
            st.write(champ.get("explanation", "Selected via multi-criteria rules."))
    else:
        st.warning("Model metadata not found. Run `dvc repro` to build.")

    st.divider()
    st.subheader("📡 Live Monitoring")
    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    st.metric("Logged Inferences", len(log_df))

    st.caption("Powered by DVC, MLflow, Optuna & Streamlit")

# -----------------------------------------------------------------------------
# Main Application Tabs
# -----------------------------------------------------------------------------
tab_predict, tab_metrics, tab_monitoring = st.tabs([
    "🚕 Live Inference",
    "📊 Model Lineage & Metrics",
    "🛡️ Data Drift & Monitoring",
])

# ------------------ TAB 1: PREDICTION ------------------
with tab_predict:
    st.header("NYC Taxi Trip Duration Prediction")
    st.write("Enter trip characteristics below to receive a real-time trip duration estimate from the champion model:")

    if model is None:
        st.error(
            f"Champion model not found at `{MODEL_PATH}`. "
            "Please run `dvc repro` to train and select the champion model."
        )
        st.stop()

    col1, col2, col3 = st.columns(3)
    with col1:
        trip_distance = st.number_input("Trip Distance (miles)", min_value=0.0, max_value=50.0, value=3.2, step=0.1)
        passenger_count = st.slider("Passenger Count", min_value=1, max_value=6, value=1)
        pickup_hour = st.slider("Pickup Hour (0-23)", min_value=0, max_value=23, value=14)
        is_weekend = st.selectbox("Is Weekend?", options=[0, 1], format_func=lambda x: "Yes (Weekend)" if x == 1 else "No (Weekday)")
    with col2:
        vendor_id = st.selectbox("Vendor ID", options=["1", "2", "6"], index=1)
        ratecode_id = st.selectbox(
            "Ratecode ID",
            options=["1", "2", "3", "4", "5", "6"],
            format_func=lambda x: {
                "1": "1 - Standard rate",
                "2": "2 - JFK",
                "3": "3 - Newark",
                "4": "4 - Nassau/Westchester",
                "5": "5 - Negotiated fare",
                "6": "6 - Group ride",
            }.get(x, x),
        )
        store_and_fwd_flag = st.selectbox("Store and Forward Flag", options=["N", "Y"])
    with col3:
        pu_location_id = st.number_input("Pickup Location ID (TLC Zone)", min_value=1, max_value=265, value=161, step=1)
        do_location_id = st.number_input("Dropoff Location ID (TLC Zone)", min_value=1, max_value=265, value=237, step=1)
        time_period = _derive_time_period(pickup_hour)
        st.text_input("Derived Time Period", value=time_period, disabled=True)

    raw_input = pd.DataFrame(
        [{
            "passenger_count": float(passenger_count),
            "trip_distance": float(trip_distance),
            "pickup_hour": int(pickup_hour),
            "is_weekend": int(is_weekend),
            "vendor_id": str(vendor_id),
            "ratecode_id": str(ratecode_id),
            "store_and_fwd_flag": str(store_and_fwd_flag),
            "pu_location_id": str(int(pu_location_id)),
            "do_location_id": str(int(do_location_id)),
            "time_period": time_period,
        }],
        columns=FEATURES,
    )
    input_data = prepare_features(raw_input)

    if st.button("Predict Trip Duration", type="primary"):
        prediction = float(model.predict(input_data)[0])
        prediction = max(0.1, prediction)

        log_inference(input_data, prediction)

        st.success(f"### Estimated Trip Duration: **{prediction:.2f} minutes**")
        m1, m2 = st.columns(2)
        m1.metric("Predicted Duration", f"{prediction:.1f} min")
        avg_speed = (trip_distance / (prediction / 60.0)) if prediction > 0 else 0.0
        m2.metric("Implied Average Speed", f"{avg_speed:.1f} mph")

# ------------------ TAB 2: MODEL LINEAGE & METRICS ------------------
with tab_metrics:
    st.header("Model Lineage & Multi-Criteria Benchmark")
    st.write("All 5 candidate regression models were tuned with Optuna and evaluated on 6 criteria to pick the production champion:")

    if COMPARISON_CSV_PATH.exists():
        comp_df = pd.read_csv(COMPARISON_CSV_PATH)
        st.dataframe(comp_df, width="stretch")
    elif selection:
        st.json(selection)
    else:
        st.info("Run `dvc repro` to generate comparison metrics.")

    if metrics:
        st.subheader("Quarantined Test Set Evaluation (Champion)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test R2", f"{metrics.get('r2', 0.0):.4f}")
        c2.metric("Test MAE", f"{metrics.get('mae', 0.0):.2f} min")
        c3.metric("Test RMSE", f"{metrics.get('rmse', 0.0):.2f} min")
        c4.metric("Median AE", f"{metrics.get('median_ae', 0.0):.2f} min")

# ------------------ TAB 3: DATA DRIFT MONITORING ------------------
with tab_monitoring:
    st.header("Production Data Drift & Quality Monitoring")
    st.write(
        "Monitoring production inputs against the reference training dataset using "
        "**Kolmogorov-Smirnov (KS)** tests for numeric features and **Chi-square** tests for categorical features."
    )

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        run_check = st.button("Run Drift Check", type="primary")

    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    if not log_df.empty:
        st.write(f"**Total production records logged:** `{len(log_df)}`")

        if run_check or len(log_df) >= 10:
            if REFERENCE_DATA_PATH.exists():
                ref_df = pd.read_csv(REFERENCE_DATA_PATH)
                report = analyze_drift(ref_df, log_df)

                status_color = "red" if report["dataset_drift_detected"] else "green"
                status_msg = "⚠️ DRIFT DETECTED" if report["dataset_drift_detected"] else "✅ HEALTHY DISTRIBUTION"

                st.markdown(f"#### Status: :{status_color}[{status_msg}]")
                st.write(
                    f"Drifted features: **{report['drifted_features']} / {report['total_features']}** "
                    f"({report['drift_share_pct']}%)"
                )

                drift_rows = []
                for feat, d in report["features"].items():
                    drift_rows.append({
                        "Feature": feat,
                        "Type": d["feature_type"],
                        "Test": d["test_type"],
                        "Status": "DRIFT ⚠️" if d["drift_detected"] else "HEALTHY ✅",
                        "p-value": round(d["p_value"], 4),
                        "Statistic": round(d["statistic"], 4),
                        "Summary": d["summary"],
                    })
                st.dataframe(pd.DataFrame(drift_rows), width="stretch")
            else:
                st.warning(f"Reference training file not found at `{REFERENCE_DATA_PATH}`.")

        with st.expander("View Recent Production Logs (Last 10 Requests)"):
            st.dataframe(log_df.tail(10), width="stretch")
    else:
        st.info("No production inferences logged yet. Head over to the 'Live Inference' tab to submit predictions.")
