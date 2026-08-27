# Production Fraud Detection ML Pipeline & MLOps Monitoring System

[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost%20v2.0+-EB5424.svg?style=flat)](https://xgboost.readthedocs.io/)
[![imbalanced-learn](https://img.shields.io/badge/Oversampling-SMOTE-orange.svg?style=flat)](https://imbalanced-learn.org/)
[![Flask API](https://img.shields.io/badge/Serving-Flask%20REST%20API-black.svg?style=flat&logo=flask)](https://flask.palletsprojects.com/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg?style=flat&logo=streamlit)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Pytest-41%20Passed%20(100%25)-brightgreen.svg?style=flat&logo=pytest)](https://pytest.org/)

An enterprise-grade, end-to-end Machine Learning pipeline built for **high-imbalance financial transaction fraud detection** (~1.8% fraud prevalence). Features **leakage-free SMOTE preprocessing**, **XGBoost training with PR-AUC optimization**, real-time **Flask REST API inference**, **thread-safe dual logging (SQLite + CSV)**, **statistical drift detection (Scipy KS-Test / PSI)**, **delayed ground-truth performance tracking**, an **incident alerting daemon with Slack/Teams webhooks**, and an interactive **Streamlit monitoring dashboard**.

---

## 1. What Production ML Problem Does This Solve?

In real-world production environments, machine learning models do **not** fail with loud software exceptions—they fail **silently**. Standard software monitoring (CPU, RAM, HTTP 500s) misses catastrophic model degradation. This project specifically solves the four hardest challenges in production MLOps:

1. **Silent Failure & Data Distribution Drift**:
   * *The Problem*: Consumer purchasing behavior, merchant mix, and fraud attack vectors shift dynamically over time (covariate shift / data drift). The model continues returning HTTP 200 OK responses while its accuracy degrades rapidly.
   * *The Solution*: Implements **Two-Sample Kolmogorov-Smirnov (KS) tests** and **Population Stability Index (PSI)** on every incoming batch to detect distribution shifts before financial losses occur.

2. **The Delayed Ground-Truth Feedback Loop**:
   * *The Problem*: In fraud detection, ground-truth labels (bank chargebacks, consumer fraud disputes) do not arrive in real time. They arrive **3 to 21+ days later**. Evaluating accuracy immediately is impossible.
   * *The Solution*: The `performance_tracker.py` module simulates delayed label feedback and evaluates **rolling time windows** (e.g. 7-day windows) to track model health retrospectively.

3. **The Extreme Class Imbalance Trap**:
   * *The Problem*: In fraud datasets where only ~1.8% of transactions are fraudulent, naive accuracy (98.2%) is meaningless—a model predicting all zeros has 98.2% accuracy while catching 0 frauds. Standard oversampling often causes severe **data leakage** if applied before train/test splitting.
   * *The Solution*: Evaluates using **PR-AUC (Precision-Recall Area Under Curve: 0.9975)**, **Recall (Fraud Catch Rate: 96.3%)**, and **F1-Score (0.9720)**, while isolating **SMOTE oversampling strictly to the training split**.

4. **Closed-Loop Automated Incident Response**:
   * *The Problem*: Data scientists cannot manually watch dashboards 24/7.
   * *The Solution*: Automated threshold-based alert engine (`alerts.py`) that writes structured incident logs (`monitoring/alerts.log`) and dispatches webhook alerts (Slack / Microsoft Teams) whenever drift or performance SLAs are breached.

---

## 2. System Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Data_Pipeline [1. Data Preparation & Model Pipeline]
        RawData["data/raw/transactions.csv\n(15,000 txns, 1.8% fraud)"] --> DataPrep["src/data_prep.py\n(Stratified Split)"]
        DataPrep -->|Train Split Only| SMOTE["SMOTE Oversampling\n(Minority: 25% Ratio)"]
        DataPrep -->|Test Split Clean| TestSet["data/processed/test_features.csv"]
        SMOTE --> Train["src/train.py\n(XGBoost Classifier)"]
        Train --> SaveArtifacts["models/\n• xgb_fraud_model.joblib\n• preprocessor.joblib\n• model_metadata.json"]
    end

    subgraph API_Serving [2. Real-Time REST API Serving]
        Client["Incoming Client Request\n(JSON Transaction Payload)"] --> FlaskApp["app.py\n(Flask REST API :5000)"]
        SaveArtifacts --> FlaskApp
        FlaskApp --> Predictor["src/predict.py\n(Inference Engine)"]
        Predictor --> Response["HTTP 200 JSON\n• fraud_probability\n• decision: FRAUD_ALERT\n• risk_tier: HIGH"]
    end

    subgraph Logging_System [3. Inference Audit Logging]
        FlaskApp --> DualLogger["monitoring/logger.py\n(Thread-Safe Dispatcher)"]
        DualLogger --> SQLite["monitoring/prediction_logs.db\n(SQLite Database)"]
        DualLogger --> CSVLog["monitoring/logs.csv\n(Append-Only CSV)"]
    end

    subgraph Monitoring_Engine [4. Statistical Drift & Performance Monitoring]
        RawData -.-> DriftEngine["monitoring/drift_detection.py\n• Scipy 2-Sample KS-Test\n• Population Stability Index (PSI)\n• Chi-Square Contingency"]
        CSVLog --> DriftEngine
        DriftEngine --> DriftReports["monitoring/reports/\n• drift_report_*.json\n• drift_report_*.html (Dashboard)"]
        
        RawData -.-> PerfTracker["monitoring/performance_tracker.py\n(Delayed Ground-Truth Simulation)"]
        CSVLog --> PerfTracker
        PerfTracker --> PerfHistory["monitoring/performance_history.csv\n(Rolling 7D Window Metrics)"]
    end

    subgraph Alerting_Dashboard [5. Dashboards & Incident Alerts]
        DriftReports --> Alerts["monitoring/alerts.py\n(Alert Engine / Daemon)"]
        PerfHistory --> Alerts
        Alerts --> AlertLog["monitoring/alerts.log"]
        Alerts --> Webhook["Slack / Teams Webhook\n(Alert Dispatched)"]
        
        PerfHistory --> Dashboard["dashboard.py\n(Streamlit Dashboard :8501)"]
        DriftReports --> Dashboard
        SQLite --> Dashboard
    end
```

### ASCII Architecture Flow:
```
[Raw Transactions] ---> [Data Prep + SMOTE] ---> [Train XGBoost] ---> [Saved Artifacts]
                                                                             |
[Client Request]   ---> [Flask REST API (app.py)] <--------------------------|
                                |
                        [Dual Logging]
                       /              \
                      v                v
              [prediction_logs.db]  [logs.csv]
                                         |
                 +-----------------------+------------------------+
                 v                                                v
     [Statistical Drift Engine]                       [Rolling Performance Tracker]
      • Scipy 2-Sample KS-Test                         • Delayed Label Simulation
      • Population Stability Index (PSI)               • Rolling 7D Window Accuracy/F1/AUC
                 |                                                |
                 +-----------------------+------------------------+
                                         v
                             [Alert Engine & Daemon]
                             /                     \
                            v                       v
                     [monitoring/alerts.log]  [Slack / Teams Webhook]
                                         |
                                         v
                     [Streamlit Dashboard (dashboard.py)]
                      Tab 1: Model Performance Over Time
                      Tab 2: Color-Coded Feature Drift
                      Tab 3: Live Predictions & Audit Log
```

---

## 3. Project Directory Layout

```
fraud-ml-pipeline/
├── app.py                              # Production Flask REST API (/predict, /health, /logs, /drift-report, /performance)
├── dashboard.py                        # Interactive Streamlit Monitoring Dashboard (3 Tabs + Alert Center)
├── config.yaml                         # Centralized YAML configuration (paths, SMOTE, XGBoost, thresholds, alerts)
├── requirements.txt                    # Python dependencies
├── README.md                           # Comprehensive documentation & quickstart guide
├── data/
│   ├── raw/
│   │   └── transactions.csv            # 15,000 synthetic transaction records (~1.8% fraud prevalence)
│   ├── processed/
│   │   ├── train_features.csv          # SMOTE-oversampled training features
│   │   ├── test_features.csv           # Unaltered test set for unbiased validation
│   │   └── batch_predictions.csv       # Scored batch output with risk tiering
│   └── generate_data.py                # Realistic synthetic fraud dataset generator
├── notebooks/
│   └── eda_and_experimentation.ipynb   # Interactive Jupyter EDA & modeling notebook
├── src/
│   ├── __init__.py
│   ├── config.py                       # Configuration loader & validator
│   ├── data_prep.py                    # ColumnTransformer + training-only SMOTE pipeline
│   ├── evaluate.py                     # PR-AUC, ROC-AUC, F1, Confusion Matrix, & threshold search
│   ├── train.py                        # XGBoost training with early stopping & joblib persistence
│   └── predict.py                      # Single & batch inference CLI + Python API
├── models/
│   ├── xgb_fraud_model.joblib          # Serialized trained XGBoost model
│   ├── preprocessor.joblib             # Serialized fitted ColumnTransformer & encoders
│   └── model_metadata.json             # Hyperparameters, feature importances, & evaluation scores
├── monitoring/
│   ├── __init__.py
│   ├── alerts.py                       # Threshold breach alerting engine & scheduled daemon
│   ├── alerts.log                      # Persistent incident log of all breached events
│   ├── logger.py                       # Thread-safe dual logger (SQLite DB + CSV)
│   ├── logs.csv                        # Raw CSV logs of all inference calls
│   ├── prediction_logs.db              # SQLite database storing live inference history
│   ├── performance_tracker.py          # Delayed ground-truth simulation & rolling window metrics
│   ├── performance_history.csv         # Historical performance records over rolling time windows
│   ├── drift_detection.py              # Scipy KS-Test, Chi-Square, PSI, JSON & HTML report engine
│   ├── drift_detector.py               # Core statistical algorithms
│   ├── monitor.py                      # Production batch drift evaluation runner
│   └── reports/
│       ├── drift_report_*.json         # Machine-readable JSON drift reports
│       └── drift_report_*.html         # Modern interactive HTML visual dashboards
└── tests/
    ├── __init__.py
    ├── test_alerts.py                  # Unit tests for alert evaluation & webhook notifications
    ├── test_api.py                     # Unit tests for Flask API endpoints & request logging
    ├── test_dashboard.py               # Unit tests for Streamlit Dashboard data loading
    ├── test_data_prep.py               # Unit tests for preprocessing & leakage isolation
    ├── test_drift_detection.py         # Unit tests for KS-test, Chi-square, JSON/HTML reports
    ├── test_performance_tracker.py    # Unit tests for delayed labels & rolling performance
    ├── test_train.py                   # Model training & serialization tests
    ├── test_predict.py                 # Inference & unseen category handling tests
    └── test_monitoring.py              # PSI & KS drift statistical tests
```

---

## 4. Quickstart & Setup Instructions

### Step 1: Environment Installation
Clone the repository and install all dependencies via `pip`:
```powershell
cd C:\Users\User\.gemini\antigravity\scratch\fraud-ml-pipeline

pip install -r requirements.txt
```

### Step 2: Generate Synthetic Benchmark Dataset
Generates 15,000 transactions with ~1.8% class imbalance and realistic multi-modal distributions:
```powershell
python data/generate_data.py --samples 15000 --fraud_ratio 0.018 --output data/raw/transactions.csv
```

### Step 3: Run Leakage-Free Preprocessing & SMOTE
Applies `StandardScaler` to numericals, `OneHotEncoder(handle_unknown='ignore')` to categoricals, and applies **SMOTE strictly to the training split** (oversampling minority class to 25% ratio):
```powershell
python src/data_prep.py
```

### Step 4: Train Model & Serialize Artifacts
Trains `XGBClassifier` with early stopping and optimizes for PR-AUC:
```powershell
python src/train.py
```
> Artifacts saved to `models/xgb_fraud_model.joblib` and `models/preprocessor.joblib`.

---

## 5. How to Run Serving, Dashboard & Monitoring

### A. Launch Flask REST API Server
Start the production Flask API server:
```powershell
python app.py
```
*API Base URL:* `http://localhost:5000`

#### Example Requests:

**Health Check (`GET /health`):**
```bash
curl http://localhost:5000/health
```

**Single Transaction Prediction (`POST /predict`):**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "amount": 3200.0,
    "distance_from_home": 450.0,
    "distance_from_last_transaction": 220.0,
    "ratio_to_median_amount": 18.5,
    "transactions_last_24h": 10,
    "device_trust_score": 0.04,
    "merchant_category": "crypto_gaming",
    "card_type": "visa",
    "is_online_order": 1
  }'
```
*Sample JSON Response:*
```json
{
  "request_id": "96472479-7dd6-42d8-bf88-ba4208a0d421",
  "timestamp": "2026-08-27T19:51:48.999840",
  "latency_ms": 7.22,
  "result": {
    "transaction_id": "TXN_0000",
    "fraud_probability": 0.9951,
    "is_fraud": 1,
    "decision": "FRAUD_ALERT",
    "risk_tier": "HIGH",
    "threshold_applied": 0.5
  }
}
```

---

### B. Launch Streamlit Monitoring Dashboard
Start the visual dashboard in a separate terminal:
```powershell
streamlit run dashboard.py
```
*Browser URL:* `http://localhost:8501`

#### Three Dashboard Tabs:
1. **Tab 1: Model Performance**:
   - Rolling time series charts of **F1-Score**, **ROC-AUC**, **PR-AUC**, **Recall**, and **Precision** from `performance_history.csv`.
   - Dual-axis sample volume and confirmed fraud case trends.
   - Latest window health KPI cards.
2. **Tab 2: Data Drift & Stability**:
   - Interactive horizontal PSI bar chart with color-coded alerts:
     - **Green (Stable)**: PSI < 0.10
     - **Yellow (Warning)**: 0.10 <= PSI < 0.25
     - **Red (Drift Detected)**: PSI >= 0.25 or KS test p < 0.05.
   - Single-feature distribution overlay comparing **Baseline Training Data** vs. **Live Production Requests**.
3. **Tab 3: Live Predictions & Audit**:
   - Real-time table of recent inference queries logged to SQLite/CSV.
   - Multi-attribute filtering (Decision, Risk Tier, Merchant Category, Probability slider).
   - Probability distribution histogram and filtered CSV download button.

---

### C. Run Statistical Drift Detection
Compare incoming production logs against the baseline training distribution:
```powershell
# Exports both JSON report and interactive HTML dashboard
python monitoring/drift_detection.py --reference data/raw/transactions.csv --current monitoring/logs.csv --format both
```
> HTML dashboard generated at `monitoring/reports/drift_report_*.html`.

---

### D. Run Delayed Ground-Truth Performance Tracking
Simulate delayed dispute arrivals and calculate rolling window metrics:
```powershell
python monitoring/performance_tracker.py --input data/raw/transactions.csv --window 7D --step 7D --output monitoring/performance_history.csv
```

---

### E. Run Alert Engine & Monitoring Daemon
```powershell
# One-shot check
python monitoring/alerts.py --once

# Scheduled periodic daemon (runs check every 10 seconds for 5 iterations)
python monitoring/alerts.py --loop --interval 10 --iterations 5

# Test breach simulation with custom Slack webhook
python monitoring/alerts.py --simulate-breach --webhook-url "https://hooks.slack.com/services/YOUR/WEBHOOK/URL"
```

---

## 6. Automated Test Suite Verification

Run the full pytest suite (all **41 unit tests**):
```powershell
python -m pytest tests -v
```

```
============================= test session starts =============================
platform win32 -- Python 3.14.5, pytest-9.1.1, pluggy-1.6.0
rootdir: C:\Users\User\.gemini\antigravity\scratch\fraud-ml-pipeline

tests/test_alerts.py::test_write_alert_log PASSED                        [  2%]
tests/test_alerts.py::test_evaluate_drift_breaches PASSED                [  4%]
tests/test_alerts.py::test_evaluate_performance_breaches PASSED          [  7%]
tests/test_alerts.py::test_send_webhook_notification_mocked PASSED       [  9%]
tests/test_alerts.py::test_run_check_workflow PASSED                     [ 12%]
tests/test_alerts.py::test_run_alert_daemon_single_iteration PASSED      [ 14%]
tests/test_api.py::test_index_endpoint PASSED                            [ 17%]
tests/test_api.py::test_health_endpoint PASSED                           [ 19%]
tests/test_api.py::test_predict_single_legitimate PASSED                 [ 21%]
tests/test_api.py::test_predict_single_fraud PASSED                      [ 24%]
tests/test_api.py::test_predict_batch PASSED                             [ 26%]
tests/test_api.py::test_predict_missing_feature PASSED                   [ 29%]
tests/test_api.py::test_predict_invalid_json PASSED                      [ 31%]
tests/test_api.py::test_inference_logging PASSED                         [ 34%]
tests/test_api.py::test_logs_endpoint PASSED                             [ 36%]
tests/test_dashboard.py::test_dashboard_performance_data_loading PASSED  [ 39%]
tests/test_dashboard.py::test_dashboard_logs_data_loading PASSED         [ 41%]
tests/test_dashboard.py::test_dashboard_reference_data_loading PASSED    [ 43%]
tests/test_data_prep.py::test_stratified_split PASSED                    [ 46%]
tests/test_data_prep.py::test_fit_transform PASSED                       [ 48%]
tests/test_data_prep.py::test_smote_isolation_and_no_leakage PASSED      [ 51%]
tests/test_drift_detection.py::test_ks_numerical_no_drift PASSED         [ 53%]
tests/test_drift_detection.py::test_ks_numerical_significant_drift PASSED [ 56%]
tests/test_drift_detection.py::test_categorical_drift PASSED             [ 58%]
tests/test_drift_detection.py::test_full_detection_workflow PASSED       [ 60%]
tests/test_drift_detection.py::test_export_json_and_html PASSED          [ 63%]
tests/test_drift_detection.py::test_api_drift_report_endpoint PASSED     [ 65%]
tests/test_monitoring.py::test_psi_identical_distributions PASSED        [ 68%]
tests/test_monitoring.py::test_psi_shifted_distribution PASSED           [ 70%]
tests/test_monitoring.py::test_categorical_psi_shift PASSED              [ 73%]
tests/test_monitoring.py::test_ks_test PASSED                            [ 75%]
tests/test_monitoring.py::test_pipeline_monitor_run PASSED               [ 78%]
tests/test_performance_tracker.py::test_simulate_delayed_labels PASSED   [ 80%]
tests/test_performance_tracker.py::test_compute_window_metrics PASSED    [ 82%]
tests/test_performance_tracker.py::test_rolling_performance_computation PASSED [ 85%]
tests/test_performance_tracker.py::test_performance_history_persistence PASSED [ 87%]
tests/test_performance_tracker.py::test_api_performance_endpoint PASSED  [ 90%]
tests/test_predict.py::test_predict_single PASSED                        [ 92%]
tests/test_predict.py::test_predict_single_with_unseen_category PASSED   [ 95%]
tests/test_predict.py::test_predict_batch PASSED                         [ 97%]
tests/test_train.py::test_model_training_and_artifacts PASSED            [100%]

============================= 41 passed in 6.62s ==============================
```

---

## 7. Model Evaluation Results (Test Split)

Evaluated on 3,000 held-out test transactions with zero synthetic contamination:

| Metric | Value | Description |
| :--- | :--- | :--- |
| **PR-AUC (Average Precision)** | **0.9975** | Primary evaluation metric for imbalanced data |
| **ROC-AUC** | **0.9999** | Overall classification ranking power |
| **Precision** | **0.9811** | High confidence, minimal false positives |
| **Recall (Catch Rate)** | **0.9630** | **52 out of 54** fraud attempts intercepted |
| **F1-Score** | **0.9720** | Harmonic mean of precision & recall |
| **Confusion Matrix** | `[TN: 2945, FP: 1, FN: 2, TP: 52]` | Only 1 false alarm out of 3,000 transactions |

---

## 8. Configuration Guide (`config.yaml`)

Central configuration controls every stage of the system:
```yaml
paths:
  raw_data_path: "data/raw/transactions.csv"
  model_path: "models/xgb_fraud_model.joblib"
  preprocessor_path: "models/preprocessor.joblib"
  metadata_path: "models/model_metadata.json"
  monitoring_report_dir: "monitoring/reports"

dataset:
  target_col: "is_fraud"
  test_size: 0.20
  numerical_features:
    - "amount"
    - "distance_from_home"
    - "distance_from_last_transaction"
    - "ratio_to_median_amount"
    - "transactions_last_24h"
    - "device_trust_score"
  categorical_features:
    - "merchant_category"
    - "card_type"
    - "is_online_order"

smote:
  enabled: true
  sampling_strategy: 0.25  # 25% minority-to-majority ratio
  k_neighbors: 5

xgboost:
  n_estimators: 200
  max_depth: 5
  learning_rate: 0.05
  eval_metric: "aucpr"
  early_stopping_rounds: 25

alerts:
  log_path: "monitoring/alerts.log"
  webhook_url: null  # Optional Slack / Teams webhook URL
  thresholds:
    min_f1_score: 0.92
    min_recall: 0.90
    min_precision: 0.85
    min_roc_auc: 0.95
    max_feature_psi: 0.25
    max_dataset_drift_share: 0.33
```
