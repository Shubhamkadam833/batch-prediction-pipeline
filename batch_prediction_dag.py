"""
================================================================================
  FILE        : dags/batch_prediction_dag.py
  PURPOSE     : End to End Batch Prediction Pipeline DAG
  DESCRIPTION : Orchestrates a complete machine learning batch scoring workflow.
                The pipeline extracts raw feature data from PostgreSQL, runs the
                data cleaning and normalization script, executes the ML model to
                generate predictions, loads scored results into the reporting
                database, and writes a full audit log entry on every run.
                If any stage fails, the DAG alerts immediately and halts so that
                stale or partial predictions never reach Metabase dashboards.
  AUTHOR      : Data Engineering and ML Portfolio Sample
  AIRFLOW     : Apache Airflow 2.7 and above
  SCHEDULE    : Daily at 02:00 UTC after upstream feature tables are refreshed
================================================================================
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.operators.bash import BashOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook
from airflow.providers.postgres.operators.postgres import PostgresOperator
from airflow.utils.trigger_rule import TriggerRule
from airflow.models import Variable


log = logging.getLogger(__name__)


# ==============================================================================
# DEFAULT ARGUMENTS
# Applied to every task unless individually overridden.
# One retry with a 3 minute delay handles transient database or network issues
# without requiring manual intervention for short lived failures.
# ==============================================================================

DEFAULT_ARGS = {
    "owner"             : "ml_engineering",
    "depends_on_past"   : False,
    "email_on_failure"  : True,
    "email_on_retry"    : False,
    "email"             : ["ml_alerts@yourcompany.com"],
    "retries"           : 1,
    "retry_delay"       : timedelta(minutes=3),
    "execution_timeout" : timedelta(hours=3),
}


# ==============================================================================
# CONFIGURATION
# All tunable parameters are read from Airflow Variables so the DAG can be
# reconfigured for dev, staging, and production without code changes.
# ==============================================================================

POSTGRES_CONN_ID        = "postgres_ml_default"
SCRIPTS_DIR             = Variable.get("SCRIPTS_DIR", default_var="/opt/airflow/scripts")
MODEL_PATH              = Variable.get("MODEL_PATH",  default_var="/opt/airflow/models/churn_model.pkl")
RAW_FEATURES_TABLE      = Variable.get("RAW_FEATURES_TABLE",  default_var="ml_features.raw_customer_features")
CLEAN_FEATURES_PATH     = Variable.get("CLEAN_FEATURES_PATH", default_var="/tmp/clean_features.csv")
PREDICTIONS_PATH        = Variable.get("PREDICTIONS_PATH",    default_var="/tmp/predictions.csv")
MIN_FEATURE_ROW_COUNT   = int(Variable.get("MIN_FEATURE_ROW_COUNT", default_var=500))
PREDICTION_SCHEMA       = Variable.get("PREDICTION_SCHEMA", default_var="ml_predictions")


# ==============================================================================
# PYTHON CALLABLE: FEATURE TABLE FRESHNESS CHECK
# Verifies that the upstream feature table was updated with today's data before
# the pipeline does any work. A stale feature table means the model would score
# yesterday's customers again, producing duplicate and misleading predictions.
# ==============================================================================

def check_feature_table_freshness(**context) -> str:
    """
    Query the feature table and confirm today's records exist and are sufficient.

    Uses the Airflow logical execution date so checks are always tied to the
    correct business day regardless of when a backfill or manual trigger runs.

    Returns
    -------
    str
        Task ID of the next branch to execute. Routes to proceed if data is
        fresh and sufficient, or to the halt branch otherwise.
    """

    execution_date = context["ds"]
    log.info(f"FRESHNESS CHECK  Verifying feature data exists for {execution_date}")

    hook = PostgresHook(postgres_conn_id=POSTGRES_CONN_ID)

    freshness_sql = f"""
        SELECT COUNT(*) AS row_count
        FROM {RAW_FEATURES_TABLE}
        WHERE DATE(feature_updated_at) = '{execution_date}'
          AND is_active = TRUE
    """

    result     = hook.get_first(freshness_sql)
    row_count  = result[0] if result else 0

    log.info(
        f"FRESHNESS CHECK  Found {row_count} feature rows for {execution_date}. "
        f"Minimum required: {MIN_FEATURE_ROW_COUNT}"
    )

    if row_count < MIN_FEATURE_ROW_COUNT:
        log.warning(
            f"FRESHNESS CHECK  INSUFFICIENT DATA. Only {row_count} rows found. "
            "Routing to halt branch."
        )
        return "halt_insufficient_feature_data"

    log.info("FRESHNESS CHECK  Feature data is fresh and sufficient. Proceeding.")
    return "confirm_features_ready"


# ==============================================================================
# PYTHON CALLABLE: EXTRACT RAW FEATURES
# Pulls today's feature rows from PostgreSQL and writes them to a CSV on the
# Airflow worker's local filesystem for the cleaning script to consume.
# Using XCom to pass the row count downstream so subsequent tasks can log it.
# ==============================================================================

def extract_raw_features(**context) -> int:
    """
    Extract raw feature records for today's batch from PostgreSQL.

    Writes the extracted rows to CLEAN_FEATURES_PATH as a staging CSV that
    the data cleaning script will read, normalize, and overwrite in place.

    Returns
    -------
    int
        Number of raw feature rows extracted. Pushed to XCom automatically
        via the return value so downstream tasks can reference it.
    """

    execution_date = context["ds"]
    log.info(f"EXTRACT  Pulling raw features for {execution_date}")

    hook = PostgresHook(postgres_conn_id=POSTGRES_CONN_ID)

    extract_sql = f"""
        SELECT
            customer_id,
            age,
            tenure_months,
            monthly_charges,
            total_charges,
            num_products,
            support_tickets_last_90d,
            avg_session_minutes,
            days_since_last_login,
            payment_method,
            contract_type,
            region,
            has_dependents,
            has_partner,
            paperless_billing,
            feature_updated_at
        FROM {RAW_FEATURES_TABLE}
        WHERE DATE(feature_updated_at) = '{execution_date}'
          AND is_active = TRUE
        ORDER BY customer_id
    """

    df = hook.get_pandas_df(extract_sql)
    row_count = len(df)

    df.to_csv(CLEAN_FEATURES_PATH, index=False)

    log.info(
        f"EXTRACT  Wrote {row_count} raw feature rows to {CLEAN_FEATURES_PATH}"
    )

    return row_count


# ==============================================================================
# PYTHON CALLABLE: VALIDATE PREDICTION OUTPUT
# After the model scoring script runs, confirm that the predictions file exists,
# contains the expected columns, and has a plausible row count and score range.
# A missing output file or implausible scores mean the model script failed
# silently, which is the most dangerous kind of ML pipeline failure.
# ==============================================================================

def validate_prediction_output(**context) -> None:
    """
    Validate the predictions CSV produced by the model scoring script.

    Checks performed:
      1. File exists and is non empty
      2. Required columns are present
      3. Row count matches the extracted feature count from XCom
      4. Prediction scores are bounded between 0.0 and 1.0
      5. No null values in customer_id or prediction_score

    Raises
    ------
    ValueError
        If any validation check fails. The message lists all failures so
        engineers see the complete picture in one alert.
    FileNotFoundError
        If the predictions CSV file does not exist at PREDICTIONS_PATH.
    """

    import pandas as pd

    log.info(f"VALIDATE PREDICTIONS  Checking output file: {PREDICTIONS_PATH}")

    if not Path(PREDICTIONS_PATH).exists():
        raise FileNotFoundError(
            f"Predictions file not found at {PREDICTIONS_PATH}. "
            "The model scoring script may have failed silently."
        )

    df = pd.read_csv(PREDICTIONS_PATH)

    if df.empty:
        raise ValueError(
            "Predictions CSV is empty. The model scoring script produced no output."
        )

    errors = []

    # CHECK 1: Required columns must be present
    required_cols = [
        "customer_id",
        "prediction_score",
        "prediction_label",
        "model_version",
        "scored_at",
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        errors.append(
            f"Predictions file is missing required columns: {missing_cols}"
        )

    # CHECK 2: Row count must match extracted feature count
    extracted_count = context["ti"].xcom_pull(task_ids="extract_raw_features")
    if extracted_count and len(df) != extracted_count:
        errors.append(
            f"Prediction row count {len(df)} does not match "
            f"extracted feature count {extracted_count}. "
            "Some customers may not have been scored."
        )

    # CHECK 3: Prediction scores must be valid probabilities between 0 and 1
    if "prediction_score" in df.columns:
        out_of_range = df[
            (df["prediction_score"] < 0.0) | (df["prediction_score"] > 1.0)
        ]
        if not out_of_range.empty:
            errors.append(
                f"{len(out_of_range)} prediction scores are outside the valid "
                "range of 0.0 to 1.0. Check the model output calibration."
            )

    # CHECK 4: No null customer IDs or prediction scores
    if "customer_id" in df.columns:
        null_ids = df["customer_id"].isnull().sum()
        if null_ids > 0:
            errors.append(
                f"{null_ids} rows have null customer_id in the predictions file."
            )

    if "prediction_score" in df.columns:
        null_scores = df["prediction_score"].isnull().sum()
        if null_scores > 0:
            errors.append(
                f"{null_scores} rows have null prediction_score. "
                "These customers were not scored successfully."
            )

    if errors:
        combined = "\n".join(errors)
        log.error(
            f"VALIDATE PREDICTIONS  {len(errors)} check(s) FAILED:\n{combined}"
        )
        raise ValueError(
            f"Prediction output validation failed with {len(errors)} error(s):\n"
            f"{combined}"
        )

    log.info(
        f"VALIDATE PREDICTIONS  All checks PASSED. "
        f"{len(df)} prediction rows are valid and ready to load."
    )


# ==============================================================================
# PYTHON CALLABLE: WRITE AUDIT LOG ENTRY
# After every successful pipeline run, write a summary record to the audit
# table. This is the traceable record that answers questions like:
# "Which model version scored customers on January 15?" or
# "How many customers were excluded from the January batch and why?"
# ==============================================================================

def write_audit_log(**context) -> None:
    """
    Insert a pipeline run summary into the ml_predictions.batch_run_audit table.

    Pulls row counts and model version from XCom to build the complete record.
    This entry is permanent and should never be deleted from the audit table.
    """

    import pandas as pd

    execution_date  = context["ds"]
    extracted_count = context["ti"].xcom_pull(task_ids="extract_raw_features") or 0

    model_version = "UNKNOWN"
    scored_count  = 0

    if Path(PREDICTIONS_PATH).exists():
        try:
            pred_df       = pd.read_csv(PREDICTIONS_PATH)
            scored_count  = len(pred_df)
            if "model_version" in pred_df.columns and not pred_df.empty:
                model_version = pred_df["model_version"].iloc[0]
        except Exception as exc:
            log.warning(f"AUDIT LOG  Could not read predictions for audit: {exc}")

    hook = PostgresHook(postgres_conn_id=POSTGRES_CONN_ID)

    audit_sql = f"""
        INSERT INTO {PREDICTION_SCHEMA}.batch_run_audit (
            execution_date,
            model_version,
            extracted_feature_count,
            scored_customer_count,
            pipeline_status,
            dag_run_id,
            recorded_at
        ) VALUES (
            '{execution_date}',
            '{model_version}',
            {extracted_count},
            {scored_count},
            'SUCCESS',
            '{context["run_id"]}',
            NOW()
        )
    """

    hook.run(audit_sql)
    log.info(
        f"AUDIT LOG  Written for {execution_date}. "
        f"Model: {model_version} | Scored: {scored_count} customers."
    )


# ==============================================================================
# DAG DEFINITION
# Scheduled daily at 02:00 UTC. max_active_runs=1 prevents overlapping
# batch jobs that would score the same customers twice.
# ==============================================================================

with DAG(
    dag_id            = "batch_prediction_pipeline",
    default_args      = DEFAULT_ARGS,
    description       = "End to end batch ML scoring pipeline with PostgreSQL and Metabase reporting",
    schedule_interval = "0 2 * * *",
    start_date        = datetime(2024, 1, 1),
    catchup           = False,
    max_active_runs   = 1,
    tags              = ["ml", "batch", "predictions", "churn", "metabase"],
    doc_md            = """
## Batch Prediction Pipeline

Runs the full daily batch scoring workflow:

1. Verify upstream feature table has fresh data for today
2. Extract raw customer features from PostgreSQL to staging CSV
3. Run data cleaning and normalization script on the raw features
4. Execute model scoring script to generate churn probability scores
5. Validate prediction output file for completeness and score range
6. Load validated predictions into PostgreSQL reporting tables
7. Write audit log record confirming the run details
    """,
) as dag:


    # --------------------------------------------------------------------------
    # TASK: pipeline_start
    # Entry point node. Makes the DAG graph readable at a glance.
    # --------------------------------------------------------------------------

    pipeline_start = EmptyOperator(
        task_id = "pipeline_start",
    )


    # --------------------------------------------------------------------------
    # TASK: check_feature_table_freshness
    # Branch task. Routes to proceed or halt based on feature row count.
    # --------------------------------------------------------------------------

    check_feature_freshness = BranchPythonOperator(
        task_id         = "check_feature_table_freshness",
        python_callable = check_feature_table_freshness,
        provide_context = True,
    )


    # --------------------------------------------------------------------------
    # TASK: halt_insufficient_feature_data
    # Terminal halt node when feature data is missing or insufficient.
    # --------------------------------------------------------------------------

    halt_insufficient_feature_data = EmptyOperator(
        task_id = "halt_insufficient_feature_data",
    )


    # --------------------------------------------------------------------------
    # TASK: confirm_features_ready
    # Proceed branch confirmation node.
    # --------------------------------------------------------------------------

    confirm_features_ready = EmptyOperator(
        task_id = "confirm_features_ready",
    )


    # --------------------------------------------------------------------------
    # TASK: extract_raw_features
    # Pulls raw feature rows from PostgreSQL and writes staging CSV.
    # Returns row count via XCom for downstream validation tasks.
    # --------------------------------------------------------------------------

    extract_raw_features = PythonOperator(
        task_id         = "extract_raw_features",
        python_callable = extract_raw_features,
        provide_context = True,
    )


    # --------------------------------------------------------------------------
    # TASK: run_data_cleaning_script
    # Runs the standalone data cleaning Python script via BashOperator.
    # Using BashOperator here keeps the cleaning script independently
    # executable outside Airflow for local testing and debugging.
    # --------------------------------------------------------------------------

    run_data_cleaning_script = BashOperator(
        task_id       = "run_data_cleaning_script",
        bash_command  = (
            f"python {SCRIPTS_DIR}/data_cleaning.py "
            f"--input {CLEAN_FEATURES_PATH} "
            f"--output {CLEAN_FEATURES_PATH}"
        ),
    )


    # --------------------------------------------------------------------------
    # TASK: run_model_scoring_script
    # Runs the model scoring Python script that loads the trained model,
    # applies it to the clean features, and writes predictions to CSV.
    # --------------------------------------------------------------------------

    run_model_scoring_script = BashOperator(
        task_id       = "run_model_scoring_script",
        bash_command  = (
            f"python {SCRIPTS_DIR}/model_scoring.py "
            f"--features {CLEAN_FEATURES_PATH} "
            f"--model {MODEL_PATH} "
            f"--output {PREDICTIONS_PATH}"
        ),
    )


    # --------------------------------------------------------------------------
    # TASK: validate_prediction_output
    # Validates the predictions CSV before it touches the reporting database.
    # --------------------------------------------------------------------------

    validate_predictions = PythonOperator(
        task_id         = "validate_prediction_output",
        python_callable = validate_prediction_output,
        provide_context = True,
    )


    # --------------------------------------------------------------------------
    # TASK: load_predictions_to_postgres
    # Runs the loader script that writes validated predictions to PostgreSQL
    # tables structured for Metabase dashboard queries.
    # --------------------------------------------------------------------------

    load_predictions_to_postgres = BashOperator(
        task_id       = "load_predictions_to_postgres",
        bash_command  = (
            f"python {SCRIPTS_DIR}/load_predictions.py "
            f"--predictions {PREDICTIONS_PATH}"
        ),
    )


    # --------------------------------------------------------------------------
    # TASK: write_pipeline_audit_log
    # Writes the run summary to the permanent audit table.
    # --------------------------------------------------------------------------

    write_pipeline_audit_log = PythonOperator(
        task_id         = "write_pipeline_audit_log",
        python_callable = write_audit_log,
        provide_context = True,
    )


    # --------------------------------------------------------------------------
    # TASK: pipeline_complete
    # Terminal success node. TriggerRule allows this to run even when the
    # halt branch was taken, so the DAG always closes cleanly.
    # --------------------------------------------------------------------------

    pipeline_complete = EmptyOperator(
        task_id      = "pipeline_complete",
        trigger_rule = TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS,
    )


    # --------------------------------------------------------------------------
    # TASK DEPENDENCIES
    # --------------------------------------------------------------------------

    pipeline_start >> check_feature_freshness

    check_feature_freshness >> halt_insufficient_feature_data >> pipeline_complete
    check_feature_freshness >> confirm_features_ready

    (
        confirm_features_ready
        >> extract_raw_features
        >> run_data_cleaning_script
        >> run_model_scoring_script
        >> validate_predictions
        >> load_predictions_to_postgres
        >> write_pipeline_audit_log
        >> pipeline_complete
    )
