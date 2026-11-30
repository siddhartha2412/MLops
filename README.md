# 🚕 NYC Taxi Duration Prediction — End-to-End MLOps Pipeline & Production System

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![DVC](https://img.shields.io/badge/DVC-Pipeline%20Versioned-945DD6?style=flat&logo=dvc&logoColor=white)](https://dvc.org/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking%20Enabled-0194E2?style=flat&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Optuna](https://img.shields.io/badge/Optuna-Bayesian%20HPT-2882C7?style=flat)](https://optuna.org/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=flat&logo=docker&logoColor=white)](https://www.docker.com/)
[![CI/CD](https://img.shields.io/badge/GitHub%20Actions-Automated%20CI%2FCD-2088FF?style=flat&logo=github-actions&logoColor=white)](https://github.com/features/actions)
[![Pytest](https://img.shields.io/badge/Pytest-10%20Passed-0A9EDC?style=flat&logo=pytest&logoColor=white)](https://docs.pytest.org/)

An enterprise-ready, reproducible Machine Learning Operations (MLOps) system built on NYC Yellow Taxi trip duration prediction. The project implements the full production ML lifecycle: **data versioning, automated multi-model Bayesian hyperparameter search, multi-criteria champion selection, test-set quarantine, containerized serving, CI/CD quality gates, and automated production data drift alerting with continuous retraining (CT)**.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph Data_Pipeline["1. DVC Data & Feature Pipeline"]
        Raw["data/raw/yellow_tripdata_2025-01.csv"] --> Ingest["src/data_ingestion.py"]
        Ingest --> Ingested["data/ingested/nyc_taxi.parquet"]
        Ingest --> Preprocess["src/data_preprocessing.py\n(Deduplication + Reproducible Sampling + Split)"]
        Preprocess --> Splits["data/processed/train.csv\ndata/processed/test.csv"]
        Splits --> Features["src/feature_engineering.py\n(Temporal Feature Extraction + Leakage-Free Separation)"]
        Features --> TrainFeat["X_train.csv / y_train.csv"]
        Features --> TestFeat["X_test.csv / y_test.csv (Quarantined)"]
    end

    subgraph Model_Governance["2. Training & Automated Champion Selection"]
        TrainFeat --> HPT["src/model_building.py\n(Optuna Bayesian Search across 5 Regressors)"]
        HPT --> CV["5-Fold CV + Overfitting Penalty"]
        CV --> MLflow["MLflow Experiment Tracking (sqlite:///mlflow.db)"]
        CV --> Selection["Multi-Criteria Decision Matrix\n• Overfitting Gap < 8.0 pp (Hard Filter)\n• Val R2 within 2.0 pp Tolerance\n• Cost = 0.4*Size + 0.3*TrainTime + 0.3*Latency"]
        Selection --> Champion["models/model.pkl (Active Champion: HistGradientBoosting)"]
        Selection --> Reports["reports/model_selection.json\nreports/model_comparison.md"]
    end

    subgraph Evaluation["3. Final Model Evaluation"]
        Champion --> Eval["src/model_evaluation.py"]
        TestFeat -.-> Eval
        Eval --> Metrics["reports/metrics.json\nreports/evaluation_details.json"]
    end

    subgraph CI_CD["4. GitHub Actions CI/CD Pipeline (main.yaml)"]
        Reproduce["dvc repro"] --> Tests["pytest tests/ -v (10 Tests)"]
        Tests --> Gate["Quality Gate:\n• Test R2 >= 0.60\n• Gap < 8.0 pp\n• No Heuristic Fallback"]
        Gate --> DockerBuild["Docker Build (Non-root user)"]
        DockerBuild --> SmokeTest["Container Smoke Test (Healthcheck Poll)"]
        SmokeTest --> DockerHub["Docker Hub Registry (latest & SHA)"]
    end

    subgraph Serving_Monitoring["5. Serving & Production Monitoring"]
        Champion --> App["app.py (Streamlit Web Portal)"]
        App --> Logs["data/monitoring/inference_logs.csv\n(Canonical 12-Column Payload Log)"]
        Logs --> Drift["src/monitor_drift.py\n(KS Test + Chi-Square Statistical Drift Tests)"]
        Drift --> DriftReports["reports/drift_report.html\nreports/drift_report.json\nreports/drift_alert.md"]
    end

    subgraph Continuous_Training["6. Automated Alerting & Retraining Loop"]
        DriftReports --> ScheduledAction[".github/workflows/scheduled_drift_retrain.yaml\n(Weekly Cron / Manual Dispatch)"]
        ScheduledAction --> CheckDrift{"Dataset Drift >= 50%?"}
        CheckDrift -- Yes --> AlertTrigger["🚨 Automated Alert\n• GitHub Issue Incident Created\n• Webhook Dispatched (Slack/Discord)"]
        AlertTrigger --> AutoRetrain["⚙️ Continuous Training (CT)\ndvc repro -> Quality Gate -> Commit Artifacts"]
        AutoRetrain -.->|Updates Model| Champion
        CheckDrift -- No --> Sleep["✅ Distribution Healthy\nRetraining Skipped (Zero Compute Wasted)"]
    end
```

---

## 📁 Repository Directory Structure

```text
├── .dvc/                                   # DVC internal configuration and cache tracking
├── .github/workflows/
│   ├── main.yaml                           # CI/CD: DVC Repro, Pytest, Quality Gate, Docker Smoke
│   └── scheduled_drift_retrain.yaml        # CT: Scheduled Drift Monitor, Alerts & Auto-Retrain
├── data/
│   ├── raw/                                # Source raw dataset (yellow_tripdata_2025-01.csv)
│   ├── ingested/                           # Ingested and validated taxi data (nyc_taxi.parquet)
│   ├── processed/                          # Train/Test splits and separated feature files
│   └── monitoring/                         # Append-only production inference logs (git-ignored)
├── experiments/
│   └── legacy_prototype.py                 # Archived initial HPT prototype script
├── models/                                 # Trained candidate models & active champion model
│   ├── DecisionTree.pkl
│   ├── ExtraTrees.pkl
│   ├── GradientBoosting.pkl
│   ├── HistGradientBoosting.pkl
│   ├── RandomForest.pkl
│   └── model.pkl                           # Active champion model used in production
├── reports/                                # Generated audit, metrics, and monitoring reports
│   ├── drift_alert.md                      # Auto-generated Markdown incident report for alerts
│   ├── drift_report.html                   # Standalone visual HTML data drift dashboard
│   ├── drift_report.json                   # Structured KS & Chi-Square drift statistics
│   ├── evaluation_details.json             # Per-model test evaluation & residual summary
│   ├── metrics.json                        # Flat metrics tracked by DVC
│   ├── model_comparison.csv                # Benchmark metrics across all 5 models
│   ├── model_comparison.md                 # Markdown benchmark table (published to CI summary)
│   └── model_selection.json                # Champion selection rationale and scoring weights
├── src/                                    # Modular pipeline source code
│   ├── __init__.py
│   ├── config.py                           # Canonical feature lists and type normalization
│   ├── data_ingestion.py                   # Validates raw TLC CSV, computes duration, strips leakage
│   ├── data_preprocessing.py               # Deduplication, reproducible sampling, and train/test split
│   ├── feature_engineering.py              # Temporal feature extraction & leakage-free separation
│   ├── model_building.py                   # Optuna HPT, 5-fold CV, multi-criteria champion selection
│   ├── model_evaluation.py                 # Independent evaluation on quarantined test set
│   └── monitor_drift.py                    # Inference logging, KS/Chi2 drift tests, and alert dispatcher
├── tests/                                  # Automated test suite (pytest)
│   ├── __init__.py
│   ├── test_data.py                        # Data validation, schema, and split checks
│   ├── test_model.py                       # Model loading, inference, unseen categories, determinism
│   └── test_monitoring.py                  # Payload logging, KS/Chi2 drift tests, and alert tests
├── .dockerignore                           # Optimized Docker build context exclusions
├── .dvcignore                              # DVC file tracking exclusions
├── .gitignore                              # Git exclusions
├── app.py                                  # Multi-tab Streamlit production web application
├── Dockerfile                              # Production container definition (secure non-root user)
├── dvc.lock                                # Cryptographic manifest of DVC stage executions
├── dvc.yaml                                # Declarative DVC pipeline definition
├── params.yaml                             # Centralized configuration parameters
├── requirements-dvc.txt                    # Training, testing, and pipeline dependencies
└── requirements.txt                        # Minimal serving dependencies for Docker runtime
```

---

## ⚡ Core MLOps Pillars in this Project

### 1. Data & Pipeline Versioning (DVC)
The 5-stage DVC pipeline is declared in `dvc.yaml`. DVC caches intermediate stages and tracks dependencies:
```bash
dvc repro
```
If code or parameters haven't changed, stages are skipped instantly via hash matching.

### 2. Multi-Model Competition & Champion Selection
Instead of blindly picking the model with the highest validation score, `src/model_building.py` conducts Bayesian Optimization (Optuna `TPESampler`) across **5 regression architectures**:
- **Decision Tree** (`DecisionTreeRegressor`)
- **Random Forest** (`RandomForestRegressor`)
- **Extra Trees** (`ExtraTreesRegressor`)
- **Gradient Boosting** (`GradientBoostingRegressor`)
- **Hist Gradient Boosting** (`HistGradientBoostingRegressor`)

**Automated Selection Rules (`params.yaml`):**
1. **Hard Overfitting Filter:** The generalization gap $(\text{Train } R^2\% - \text{Val } R^2\%)$ must be strictly $< 8.0\text{ pp}$.
2. **Validation $R^2$ Tolerance:** All eligible models within $2.0\text{ pp}$ of the best validation $R^2$ become finalists.
3. **Multi-Criteria Normalized Cost:** Finalists are ranked by a weighted cost:
   $$\text{Cost} = 0.4 \times \text{Size}_{\text{norm}} + 0.3 \times \text{TrainTime}_{\text{norm}} + 0.3 \times \text{Latency}_{\text{norm}}$$
4. **Current Champion:** **Hist Gradient Boosting (`HistGradientBoosting`)** selected with:
   - **Validation $R^2$:** `77.08%`
   - **Test $R^2$:** `78.63%` (`0.7863`)
   - **Test MAE / RMSE:** `3.15 min` / `4.93 min`
   - **Inference Latency:** `19.36 ms`
   - **Model Size:** `0.3378 MB`

### 3. Continuous Integration & Quality Gates (GitHub Actions)
Every `push` and `pull_request` to `main` triggers `.github/workflows/main.yaml`:
1. **Pipeline Reproduction:** Executes `dvc repro` (or downstream stages from committed splits when raw CSV is absent).
2. **Automated Unit Testing:** Runs `pytest tests/ -v` (10 unit/integration tests).
3. **Quality Gate:** Enforces test $R^2 \ge 0.60$, generalization gap $< 8.0\text{ pp}$, and confirms no fallback heuristic was triggered.
4. **Job Summary:** Renders the model comparison table directly into the GitHub run summary.
5. **Container Smoke Test:** Builds the Docker image, boots it in the runner, and verifies `/_stcore/health`.

### 4. Production Monitoring & Data Drift Detection
In `app.py`, every prediction request is logged to `data/monitoring/inference_logs.csv` with a canonical 12-column schema (`timestamp`, 10 model features, and `predicted_duration_minutes`).
- `src/monitor_drift.py` runs two-sample **Kolmogorov-Smirnov (KS)** tests on numeric features and **Chi-square** tests on categorical features comparing current production logs against the baseline training set (`data/processed/X_train.csv`).
- Produces `reports/drift_report.json`, `reports/drift_report.html`, and `reports/drift_alert.md`.

### 5. Automated Alerting & Continuous Training (CT)
To guard against silent production decay, `.github/workflows/scheduled_drift_retrain.yaml` runs on a weekly schedule (Mondays at 00:00 UTC) or on-demand:
- **Incident Alerts:** When dataset drift reaches the $50\%$ threshold, GitHub Actions creates a **GitHub Issue** with diagnostics from `reports/drift_alert.md` and sends a webhook alert if `ALERT_WEBHOOK_URL` is configured.
- **Self-Healing Pipeline:** Upon drift detection, the workflow triggers retraining (`dvc repro`), runs `pytest`, validates quality gates, and commits refreshed artifacts back to Git.

---

## 🚀 Quickstart Guide

### 1. Set Up Python Virtual Environment
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements-dvc.txt
```

### 2. Run the Full DVC Pipeline
```bash
dvc repro
dvc metrics show
```

### 3. Run the Automated Test Suite
```bash
pytest tests/ -v
```

### 4. Run Production Data Drift Analysis
```bash
# Normal traffic analysis:
python src/monitor_drift.py --generate-sample-data

# Simulate distribution shift (triggers alert generation):
python src/monitor_drift.py --simulate-drift
```
Open `reports/drift_report.html` in your browser to inspect the visual drift dashboard, or view `reports/drift_alert.md`.

### 5. Launch the Streamlit Production Application
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🐳 Docker Deployment

```bash
# Build the Docker image
docker build -t nyc-taxi-mlops-app:latest .

# Run the container
docker run -d -p 8501:8501 --name taxi-app nyc-taxi-mlops-app:latest

# Check container health
docker ps
```
