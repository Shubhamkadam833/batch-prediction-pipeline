# End to End Batch Prediction Pipeline

A production grade machine learning batch scoring pipeline that bridges data
engineering and ML operations. Apache Airflow orchestrates a daily workflow
that extracts raw customer features from PostgreSQL, cleans and normalizes them
through a multi stage preprocessing script, applies a trained churn prediction
model to generate probability scores, validates the output, and loads structured
results into PostgreSQL tables designed for direct Metabase dashboard consumption.
Every stage is logged, audited, and guarded against silent failures.

---

## Business Problem

Organizations running subscription products need a daily signal identifying
which customers are at risk of canceling. When this scoring process is manual
or ad hoc, three critical problems emerge:

**Predictions arrive too late or inconsistently.**
A data scientist runs a notebook once a week and emails a spreadsheet. Customer
success teams act on week old scores, missing the intervention window. This
pipeline runs automatically every morning so scores are always current.

**Model outputs never reach the people who need to act on them.**
Even when predictions are generated, they live in a CSV on someone's laptop
or in a notebook output that no one else can access. This pipeline loads
predictions directly into PostgreSQL tables that Metabase reads, so every
customer success manager sees the same live data in their dashboard without
requesting a file from the data team.

**There is no audit trail when predictions are wrong or missing.**
When a customer churns that was not flagged as high risk, there is no record
of what score they received, which model version scored them, or whether the
pipeline even ran that day. This pipeline writes a permanent audit log entry
on every run covering all of these details.

---

## Architecture

```
PostgreSQL Feature Table
(ml_features.raw_customer_features)
              |
              v
    [ Airflow DAG ]
    Schedule: 02:00 UTC daily
              |
              v
    TASK 1: Feature Freshness Check
    Confirm today's feature rows exist
    Minimum 500 rows required to proceed
    Route to halt branch if insufficient
              |
              v
    TASK 2: Extract Raw Features
    Pull today's active customer rows
    Write to staging CSV on Airflow worker
    Push row count to XCom for downstream tasks
              |
              v
    TASK 3: Run data_cleaning.py
    Stage 1: Audit raw schema null rates
    Stage 2: Drop columns above 40% null threshold
    Stage 3: Coerce, cap, and median impute numeric features
    Stage 4: Encode categoricals with LabelEncoder
    Stage 5: Normalize binary flags to 0 or 1
    Stage 6: Apply StandardScaler to all numeric columns
    Stage 7: Remove duplicate customer rows
    Stage 8: Validate clean output before saving
              |
              v
    TASK 4: Run model_scoring.py
    Load trained model from serialized .pkl file
    Separate customer ID from feature matrix
    Call predict_proba() for calibrated probabilities
    Apply 0.50 threshold for binary churn label
    Write predictions CSV with scores and metadata
              |
              v
    TASK 5: Validate Prediction Output
    Confirm predictions file exists and is non empty
    Verify all required columns are present
    Check row count matches extracted feature count
    Validate all scores are between 0.0 and 1.0
    Check for null customer IDs or null scores
    Halt and alert if any check fails
              |
              v
    TASK 6: Run load_predictions.py
    Upsert all rows into customer_predictions table
    Refresh daily_prediction_summary for Metabase KPIs
    Rebuild current_high_risk_customers outreach list
              |
              v
    TASK 7: Write Audit Log
    Record run ID, model version, scored count
    Write to batch_run_audit for permanent tracking
              |
              v
    Metabase Dashboards
    Daily churn rate trend chart
    High risk customer outreach list
    Model version tracking over time
    Batch size anomaly monitoring
```

---

## Repository Structure

```
batch_prediction_pipeline/
  dags/
    batch_prediction_dag.py         Airflow DAG with all task definitions
  scripts/
    data_cleaning.py                8 stage feature cleaning and normalization
    model_scoring.py                Batch model inference and predictions output
    load_predictions.py             PostgreSQL upsert and Metabase table refresh
  schema.sql                        Full PostgreSQL schema for all tables
  requirements.txt                  Python package dependencies
  airflow_variables.json            Template for Airflow Variable configuration
  .env.example                      Template for local database credentials
  .gitignore                        Excludes secrets, logs, and model artifacts
  README.md                         This file
```

---

## Data Cleaning Pipeline (data_cleaning.py)

The cleaning script runs 8 stages in sequence. Each stage is logged with
before and after counts so data scientists can audit exactly what changed.

| Stage | Name | What It Does |
|-------|------|--------------|
| 1 | Schema Audit | Logs null rates and unique counts for every column as a baseline |
| 2 | High Null Column Removal | Drops any feature column with more than 40% null values |
| 3 | Numeric Cleaning | Coerces to float, caps domain outliers, imputes nulls with column median |
| 4 | Categorical Encoding | Normalizes to uppercase, fills nulls with UNKNOWN, applies LabelEncoder |
| 5 | Binary Normalization | Maps all truthy variants to 1 and all falsy variants to 0 |
| 6 | Standard Scaling | Applies StandardScaler to all numeric features for model compatibility |
| 7 | Duplicate Removal | Keeps first occurrence of each customer_id per batch |
| 8 | Final Validation | Confirms clean output is non empty and ID column is intact |

---

## Model Scoring (model_scoring.py)

Loads any scikit-learn compatible model serialized with joblib. The model
must implement `predict_proba()` for calibrated probability output. The
scoring script is model agnostic: swapping in a new model requires only
updating the `MODEL_PATH` Airflow Variable, not changing any code.

For each customer the script produces:

| Field | Description |
|-------|-------------|
| `prediction_score` | Churn probability between 0.0 and 1.0 |
| `prediction_label` | 1 = predicted churn, 0 = predicted retained |
| `prediction_confidence` | Distance from 0.5 threshold. Higher = more certain |
| `model_version` | Version string embedded in the model artifact |
| `scored_at` | UTC timestamp of this scoring run |

---

## PostgreSQL Schema for Metabase

Four tables are created in the `ml_predictions` schema:

| Table | Purpose |
|-------|---------|
| `customer_predictions` | All prediction scores, one row per customer per date |
| `daily_prediction_summary` | Pre aggregated KPIs per scoring date for Metabase charts |
| `current_high_risk_customers` | Today's high risk list rebuilt fresh every run |
| `batch_run_audit` | Permanent run log for every pipeline execution |

**Why Metabase reads the summary table and not the raw predictions table:**
The `daily_prediction_summary` table is pre aggregated by `load_predictions.py`
on every run. A Metabase chart querying daily churn rate over 365 days reads
365 rows from the summary table. Reading the same thing from `customer_predictions`
would scan millions of rows on every dashboard load. The summary table is the
performance and reliability boundary between the ML pipeline and the BI layer.

---

## How This Pipeline Bridges Data Engineering and ML

**The data engineering side** handles extraction from production databases,
idempotent loading patterns, schema design for reporting performance,
audit logging, and orchestration with failure branching.

**The ML side** handles feature preprocessing consistency between training
and serving, calibrated probability scoring, model version tracking, and
risk tier segmentation for business consumption.

The gap between these two is where most batch prediction systems fail:

The model runs in a notebook but the output never reaches a dashboard.
This pipeline closes that gap by designing the PostgreSQL schema and Metabase
tables as a first class output target from the start, not as an afterthought.

The data cleaning script mirrors the preprocessing from model training.
The same StandardScaler parameters, the same median imputation strategy,
and the same categorical encoding logic are applied at inference time as were
applied during feature engineering. This prevents training and serving skew,
which is the most common and hardest to detect failure mode in deployed models.

---

## Validation Gates

The pipeline has three independent validation gates that halt execution before
bad predictions reach dashboards:

**Gate 1: Feature Freshness (Airflow BranchPythonOperator)**
If the upstream feature table does not have at least 500 fresh rows for today,
the DAG routes to the halt branch and sends an alert. No stale scoring occurs.

**Gate 2: Prediction Output Validation (Airflow PythonOperator)**
After the model script runs, a dedicated validation task checks that the output
file exists, has the correct columns, has the expected row count (matched via
XCom against the extracted feature count), and has all scores in the valid 0 to 1
range. Any failure raises a ValueError that marks the task red and halts the DAG.

**Gate 3: Pre Load Sanity Check (load_predictions.py)**
The loader script re validates independently before writing to the database.
This matters because the loader may be run manually outside the DAG context
during debugging, and it should never load invalid data regardless of how it
is invoked.

---

## Quick Start

**Step 1: Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/batch-prediction-pipeline.git
cd batch-prediction-pipeline
```

**Step 2: Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 3: Configure environment**
```bash
cp .env.example .env
# Edit .env with your PostgreSQL credentials
```

**Step 4: Apply the database schema**
```bash
psql -U your_user -d ml_db -f schema.sql
```

**Step 5: Configure Airflow connections**

In the Airflow UI under Admin > Connections, create a connection named
`postgres_ml_default` pointing to your PostgreSQL instance.

**Step 6: Import Airflow Variables**

Edit `airflow_variables.json` with your real paths, then import via
Admin > Variables > Import Variables in the Airflow UI.

**Step 7: Place your trained model**

Copy your serialized scikit-learn model to the path defined in
`MODEL_PATH`. The model must be a joblib serialized file with a
`predict_proba()` method.

**Step 8: Enable the DAG**

Toggle `batch_prediction_pipeline` to ON in the Airflow UI.
It will run at 02:00 UTC daily and send an email alert on failure.

---

## Monitoring Queries

After the pipeline runs, use these queries to monitor health:

```sql
SELECT * FROM ml_predictions.batch_run_audit
ORDER BY recorded_at DESC LIMIT 10;

SELECT * FROM ml_predictions.daily_prediction_summary
ORDER BY scoring_date DESC LIMIT 30;

SELECT risk_tier, COUNT(*), ROUND(AVG(prediction_score), 4) AS avg_score
FROM ml_predictions.current_high_risk_customers
GROUP BY risk_tier;
```

---

*Portfolio sample for Data Engineering and ML Engineering job applications.
Demonstrates Apache Airflow orchestration, scikit-learn batch inference,
PostgreSQL schema design for reporting, and Metabase integration architecture.*
