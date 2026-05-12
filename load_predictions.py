"""
================================================================================
  FILE        : scripts/load_predictions.py
  PURPOSE     : Load Validated Predictions into PostgreSQL for Metabase Reporting
  DESCRIPTION : Reads the validated predictions CSV produced by model_scoring.py,
                performs a final pre load sanity check, and upserts all records
                into the PostgreSQL predictions table using an idempotent merge
                strategy. A daily summary aggregation is then computed and
                written to a separate summary table that Metabase dashboards
                query directly for performance reasons.
                This script is the boundary between the ML pipeline and the
                business reporting layer. Metabase dashboard queries never
                touch raw prediction rows directly. They always read from
                the pre aggregated summary tables built by this script.
  AUTHOR      : Data Engineering and ML Portfolio Sample
  PYTHON      : 3.10 and above
  USAGE       : python load_predictions.py --predictions predictions.csv
================================================================================
"""

import argparse
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from sqlalchemy import create_engine, text
from dotenv import load_dotenv


# ==============================================================================
# LOGGING SETUP
# ==============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("load_predictions.log", mode="a"),
    ],
)
log = logging.getLogger(__name__)


# ==============================================================================
# CONFIGURATION
# ==============================================================================

load_dotenv()

DB_HOST     = os.getenv("DB_HOST",     "localhost")
DB_PORT     = os.getenv("DB_PORT",     "5432")
DB_NAME     = os.getenv("DB_NAME",     "ml_db")
DB_USER     = os.getenv("DB_USER",     "pipeline_user")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")

DATABASE_URL = (
    f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}"
    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# Target schema in PostgreSQL for all prediction tables
PREDICTIONS_SCHEMA = "ml_predictions"


# ==============================================================================
# SECTION 1: LOAD AND VALIDATE PREDICTIONS FILE
# ==============================================================================

def load_predictions_file(predictions_path: str) -> pd.DataFrame:
    """
    Load the predictions CSV and run a final sanity check before database write.

    This is the last line of defense before ML outputs enter the reporting
    database. Even though the Airflow DAG runs a validation task, this script
    re validates independently because it may be run outside the DAG context
    during debugging or manual reruns.

    Parameters
    ----------
    predictions_path : str
        Path to the predictions CSV file.

    Returns
    -------
    pd.DataFrame
        Validated predictions DataFrame ready for database load.

    Raises
    ------
    FileNotFoundError
        If the predictions file does not exist.
    ValueError
        If the predictions file fails any sanity check.
    """

    log.info(f"LOAD FILE  Reading predictions from: {predictions_path}")

    if not Path(predictions_path).exists():
        raise FileNotFoundError(
            f"Predictions file not found at: {predictions_path}. "
            "Confirm the model scoring step completed successfully."
        )

    df = pd.read_csv(predictions_path)

    if df.empty:
        raise ValueError(
            "Predictions CSV is empty. Nothing to load into PostgreSQL."
        )

    required_cols = [
        "customer_id",
        "prediction_score",
        "prediction_label",
        "prediction_confidence",
        "model_version",
        "scored_at",
    ]

    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Predictions file is missing required columns: {missing_cols}. "
            "Re run the model scoring step to regenerate the file."
        )

    null_ids = df["customer_id"].isnull().sum()
    if null_ids > 0:
        raise ValueError(
            f"{null_ids} rows have null customer_id. "
            "Cannot load predictions without customer identifiers."
        )

    invalid_scores = df[
        (df["prediction_score"] < 0.0) | (df["prediction_score"] > 1.0)
    ]
    if not invalid_scores.empty:
        raise ValueError(
            f"{len(invalid_scores)} rows have prediction_score outside [0.0, 1.0]. "
            "This indicates a model calibration error."
        )

    log.info(
        f"LOAD FILE  Validation passed. {len(df)} prediction rows ready to load."
    )
    return df


# ==============================================================================
# SECTION 2: UPSERT PREDICTIONS TO MAIN TABLE
# Uses INSERT ... ON CONFLICT (customer_id, DATE(scored_at)) DO UPDATE
# so re running the loader on the same predictions file is always safe.
# Each customer gets exactly one prediction row per scoring date.
# ==============================================================================

def upsert_predictions(df: pd.DataFrame, engine) -> int:
    """
    Upsert prediction rows into the ml_predictions.customer_predictions table.

    Uses a conflict target on (customer_id, scoring_date) so that re loading
    the same batch updates existing rows rather than creating duplicates.
    This is critical for idempotency when the DAG is retried after a failure.

    Parameters
    ----------
    df : pd.DataFrame
        Validated predictions DataFrame.
    engine : sqlalchemy engine
        Live database connection.

    Returns
    -------
    int
        Number of rows upserted.
    """

    log.info(f"UPSERT  Writing {len(df)} prediction rows to PostgreSQL")

    UPSERT_SQL = f"""
        INSERT INTO {PREDICTIONS_SCHEMA}.customer_predictions (
            customer_id,
            prediction_score,
            prediction_label,
            prediction_confidence,
            model_version,
            scored_at,
            scoring_date,
            loaded_at
        )
        VALUES %s
        ON CONFLICT (customer_id, scoring_date)
        DO UPDATE SET
            prediction_score      = EXCLUDED.prediction_score,
            prediction_label      = EXCLUDED.prediction_label,
            prediction_confidence = EXCLUDED.prediction_confidence,
            model_version         = EXCLUDED.model_version,
            scored_at             = EXCLUDED.scored_at,
            loaded_at             = EXCLUDED.loaded_at
    """

    loaded_at = datetime.now(timezone.utc)

    records = [
        (
            row["customer_id"],
            float(row["prediction_score"]),
            int(row["prediction_label"]),
            float(row["prediction_confidence"]),
            str(row["model_version"]),
            row["scored_at"],
            row["scored_at"][:10],
            loaded_at,
        )
        for _, row in df.iterrows()
    ]

    conn = engine.raw_connection()
    try:
        cursor = conn.cursor()
        execute_values(cursor, UPSERT_SQL, records)
        upserted = cursor.rowcount
        conn.commit()
        log.info(f"UPSERT  Successfully upserted {upserted} prediction rows")
    except Exception as exc:
        conn.rollback()
        log.error(
            f"UPSERT  Database write failed. Transaction rolled back. Error: {exc}"
        )
        raise
    finally:
        conn.close()

    return len(records)


# ==============================================================================
# SECTION 3: REFRESH METABASE SUMMARY TABLE
# Metabase dashboards do not query the raw predictions table directly.
# They query this pre aggregated daily summary table which is fast to scan
# and contains all the metrics that finance and operations teams need.
# This table is truncated and rewritten on every run so it always reflects
# the latest batch without accumulating stale rows.
# ==============================================================================

def refresh_metabase_summary(engine) -> None:
    """
    Rebuild the Metabase reporting summary table from the predictions table.

    Computes the following metrics per scoring_date and model_version:
      total_customers_scored    : Total customers in this batch
      predicted_churn_count     : Customers labeled as churn risk
      predicted_retain_count    : Customers labeled as retained
      churn_rate_pct            : Percentage predicted to churn
      avg_churn_probability     : Mean prediction score for all customers
      high_risk_count           : Customers with score >= 0.75
      medium_risk_count         : Customers with score between 0.50 and 0.74
      low_risk_count            : Customers with score below 0.50

    The summary table is the single source of truth for all Metabase questions
    and dashboards. Adding a new metric here makes it available everywhere.
    """

    log.info("METABASE SUMMARY  Refreshing daily summary table for Metabase")

    SUMMARY_SQL = f"""
        DELETE FROM {PREDICTIONS_SCHEMA}.daily_prediction_summary;

        INSERT INTO {PREDICTIONS_SCHEMA}.daily_prediction_summary (
            scoring_date,
            model_version,
            total_customers_scored,
            predicted_churn_count,
            predicted_retain_count,
            churn_rate_pct,
            avg_churn_probability,
            high_risk_count,
            medium_risk_count,
            low_risk_count,
            summary_built_at
        )
        SELECT
            scoring_date,
            model_version,
            COUNT(*)                                    AS total_customers_scored,
            SUM(prediction_label)                       AS predicted_churn_count,
            COUNT(*) - SUM(prediction_label)            AS predicted_retain_count,
            ROUND(
                100.0 * SUM(prediction_label) / NULLIF(COUNT(*), 0),
            2)                                          AS churn_rate_pct,
            ROUND(AVG(prediction_score)::NUMERIC, 4)    AS avg_churn_probability,
            SUM(CASE WHEN prediction_score >= 0.75 THEN 1 ELSE 0 END)
                                                        AS high_risk_count,
            SUM(CASE WHEN prediction_score >= 0.50
                      AND prediction_score < 0.75 THEN 1 ELSE 0 END)
                                                        AS medium_risk_count,
            SUM(CASE WHEN prediction_score < 0.50 THEN 1 ELSE 0 END)
                                                        AS low_risk_count,
            NOW()                                       AS summary_built_at
        FROM {PREDICTIONS_SCHEMA}.customer_predictions
        GROUP BY scoring_date, model_version
        ORDER BY scoring_date DESC;
    """

    with engine.connect() as conn:
        conn.execute(text(SUMMARY_SQL))
        conn.commit()

    log.info("METABASE SUMMARY  Daily summary table refreshed successfully")


# ==============================================================================
# SECTION 4: REFRESH HIGH RISK CUSTOMERS TABLE
# A separate Metabase table that contains only the current batch's high risk
# customers with their scores. Customer success and retention teams use this
# table to pull their daily outreach lists directly from Metabase.
# ==============================================================================

def refresh_high_risk_table(df: pd.DataFrame, engine) -> None:
    """
    Rebuild the high risk customers table for the current scoring batch.

    High risk is defined as prediction_score >= 0.75. This table is used
    by Metabase dashboards that display the daily churn intervention list
    for customer success teams.

    The table is replaced with the current batch on every run. Historical
    high risk records are preserved in the main customer_predictions table.

    Parameters
    ----------
    df : pd.DataFrame
        Current batch predictions DataFrame.
    engine : sqlalchemy engine
        Live database connection.
    """

    log.info("HIGH RISK TABLE  Refreshing current batch high risk customers")

    high_risk_df = df[df["prediction_score"] >= 0.75].copy()
    high_risk_df = high_risk_df.sort_values("prediction_score", ascending=False)

    log.info(
        f"HIGH RISK TABLE  {len(high_risk_df)} customers qualify as high risk "
        "(score >= 0.75) in this batch"
    )

    TRUNCATE_SQL = f"TRUNCATE TABLE {PREDICTIONS_SCHEMA}.current_high_risk_customers"

    INSERT_SQL = f"""
        INSERT INTO {PREDICTIONS_SCHEMA}.current_high_risk_customers (
            customer_id,
            prediction_score,
            prediction_confidence,
            model_version,
            scoring_date,
            risk_tier
        )
        VALUES %s
    """

    records = [
        (
            row["customer_id"],
            float(row["prediction_score"]),
            float(row["prediction_confidence"]),
            str(row["model_version"]),
            row["scored_at"][:10],
            "CRITICAL" if row["prediction_score"] >= 0.90 else "HIGH",
        )
        for _, row in high_risk_df.iterrows()
    ]

    conn = engine.raw_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(TRUNCATE_SQL)
        if records:
            execute_values(cursor, INSERT_SQL, records)
        conn.commit()
        log.info(
            f"HIGH RISK TABLE  Wrote {len(records)} high risk customers "
            f"({sum(1 for r in records if r[5] == 'CRITICAL')} CRITICAL, "
            f"{sum(1 for r in records if r[5] == 'HIGH')} HIGH)"
        )
    except Exception as exc:
        conn.rollback()
        log.error(f"HIGH RISK TABLE  Write failed. Rolled back. Error: {exc}")
        raise
    finally:
        conn.close()


# ==============================================================================
# SECTION 5: MAIN LOADER PIPELINE
# ==============================================================================

def run_loader_pipeline(predictions_path: str) -> dict:
    """
    Execute the full predictions loader pipeline.

    Parameters
    ----------
    predictions_path : str
        Path to the validated predictions CSV.

    Returns
    -------
    dict
        Run summary with load counts and table refresh status.
    """

    log.info("=" * 72)
    log.info(f"LOADER PIPELINE  Starting predictions load from: {predictions_path}")
    log.info("=" * 72)

    engine = create_engine(DATABASE_URL, pool_pre_ping=True)

    df             = load_predictions_file(predictions_path)
    upserted_count = upsert_predictions(df, engine)
    refresh_metabase_summary(engine)
    refresh_high_risk_table(df, engine)

    report = {
        "predictions_path"  : predictions_path,
        "total_loaded"      : upserted_count,
        "high_risk_loaded"  : int((df["prediction_score"] >= 0.75).sum()),
        "churn_rate_pct"    : round(
            100.0 * df["prediction_label"].mean(), 2
        ),
        "avg_score"         : round(float(df["prediction_score"].mean()), 4),
        "model_version"     : str(df["model_version"].iloc[0]),
        "tables_refreshed"  : [
            f"{PREDICTIONS_SCHEMA}.customer_predictions",
            f"{PREDICTIONS_SCHEMA}.daily_prediction_summary",
            f"{PREDICTIONS_SCHEMA}.current_high_risk_customers",
        ],
        "completed_at"      : datetime.now(timezone.utc).isoformat(),
    }

    log.info(f"LOADER PIPELINE  Complete. Summary: {report}")
    log.info("=" * 72)
    return report


# ==============================================================================
# ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load validated ML predictions into PostgreSQL for Metabase reporting"
    )
    parser.add_argument(
        "--predictions",
        required=True,
        help="Path to the validated predictions CSV file"
    )
    args = parser.parse_args()

    run_loader_pipeline(args.predictions)
