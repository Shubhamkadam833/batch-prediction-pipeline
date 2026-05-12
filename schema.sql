/*
================================================================================
  FILE      : schema.sql
  PURPOSE   : PostgreSQL schema for the Batch Prediction Pipeline
  DATABASE  : PostgreSQL 14 and above
  AUTHOR    : Data Engineering and ML Portfolio Sample

  HOW TO APPLY:
  Run this once against your target database before the first pipeline run.
  Fully idempotent. Safe to run again on an existing database.

    psql -U your_user -d ml_db -f schema.sql

  SCHEMA LAYOUT:
  ml_features     : Raw and processed feature tables (source for scoring)
  ml_predictions  : Prediction results and Metabase reporting tables
================================================================================
*/


/* ============================================================
   SCHEMAS
   ============================================================ */

CREATE SCHEMA IF NOT EXISTS ml_features;
CREATE SCHEMA IF NOT EXISTS ml_predictions;


/* ============================================================
   TABLE: ml_features.raw_customer_features
   The upstream feature table populated by the feature engineering
   pipeline before this scoring pipeline runs. The scoring DAG
   reads from this table at extraction time.
   ============================================================ */

CREATE TABLE IF NOT EXISTS ml_features.raw_customer_features (
    customer_id                 TEXT            NOT NULL,
    age                         INTEGER,
    tenure_months               INTEGER,
    monthly_charges             NUMERIC(10, 2),
    total_charges               NUMERIC(12, 2),
    num_products                INTEGER,
    support_tickets_last_90d    INTEGER,
    avg_session_minutes         NUMERIC(10, 2),
    days_since_last_login       INTEGER,
    payment_method              TEXT,
    contract_type               TEXT,
    region                      TEXT,
    has_dependents              BOOLEAN         DEFAULT FALSE,
    has_partner                 BOOLEAN         DEFAULT FALSE,
    paperless_billing           BOOLEAN         DEFAULT FALSE,
    is_active                   BOOLEAN         DEFAULT TRUE,
    feature_updated_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    CONSTRAINT pk_raw_features PRIMARY KEY (customer_id)
);

COMMENT ON TABLE  ml_features.raw_customer_features IS
    'Raw customer features used as input to the batch scoring pipeline.';

COMMENT ON COLUMN ml_features.raw_customer_features.feature_updated_at IS
    'Timestamp used by the DAG freshness check to confirm daily refresh occurred.';

COMMENT ON COLUMN ml_features.raw_customer_features.is_active IS
    'Soft delete flag. Inactive customers are excluded from batch scoring.';


/* ============================================================
   TABLE: ml_predictions.customer_predictions
   Core prediction results table. One row per customer per scoring date.
   The unique constraint on (customer_id, scoring_date) enables the
   idempotent upsert pattern in load_predictions.py.
   ============================================================ */

CREATE TABLE IF NOT EXISTS ml_predictions.customer_predictions (
    id                      BIGSERIAL       NOT NULL,
    customer_id             TEXT            NOT NULL,
    prediction_score        NUMERIC(8, 6)   NOT NULL
                            CHECK (prediction_score >= 0.0 AND prediction_score <= 1.0),
    prediction_label        SMALLINT        NOT NULL
                            CHECK (prediction_label IN (0, 1)),
    prediction_confidence   NUMERIC(8, 6)   NOT NULL,
    model_version           TEXT            NOT NULL,
    scored_at               TIMESTAMPTZ     NOT NULL,
    scoring_date            DATE            NOT NULL,
    loaded_at               TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    CONSTRAINT pk_customer_predictions         PRIMARY KEY (id),
    CONSTRAINT uq_customer_scoring_date        UNIQUE (customer_id, scoring_date)
);

COMMENT ON TABLE  ml_predictions.customer_predictions IS
    'ML model prediction scores for all customers. One row per customer per scoring date.';

COMMENT ON COLUMN ml_predictions.customer_predictions.prediction_score IS
    'Churn probability score between 0.0 and 1.0 output by predict_proba().';

COMMENT ON COLUMN ml_predictions.customer_predictions.prediction_label IS
    '1 = predicted to churn. 0 = predicted to be retained.';

COMMENT ON COLUMN ml_predictions.customer_predictions.prediction_confidence IS
    'Absolute distance from 0.5 decision boundary. Higher = more confident prediction.';

COMMENT ON COLUMN ml_predictions.customer_predictions.model_version IS
    'Version identifier embedded in the model artifact at training time.';


/* ============================================================
   TABLE: ml_predictions.daily_prediction_summary
   Pre aggregated summary table built by load_predictions.py.
   Metabase dashboards query this table for all charts and KPIs.
   Never query customer_predictions directly from Metabase for
   performance reasons. Always use this summary table.
   ============================================================ */

CREATE TABLE IF NOT EXISTS ml_predictions.daily_prediction_summary (
    id                          BIGSERIAL       NOT NULL,
    scoring_date                DATE            NOT NULL,
    model_version               TEXT            NOT NULL,
    total_customers_scored      INTEGER         NOT NULL,
    predicted_churn_count       INTEGER         NOT NULL,
    predicted_retain_count      INTEGER         NOT NULL,
    churn_rate_pct              NUMERIC(6, 2)   NOT NULL,
    avg_churn_probability       NUMERIC(8, 4)   NOT NULL,
    high_risk_count             INTEGER         NOT NULL,
    medium_risk_count           INTEGER         NOT NULL,
    low_risk_count              INTEGER         NOT NULL,
    summary_built_at            TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    CONSTRAINT pk_daily_summary PRIMARY KEY (id)
);

COMMENT ON TABLE  ml_predictions.daily_prediction_summary IS
    'Pre aggregated daily scoring summary for Metabase dashboards. Rebuilt on every pipeline run.';

COMMENT ON COLUMN ml_predictions.daily_prediction_summary.high_risk_count IS
    'Customers with prediction_score >= 0.75. Priority intervention targets.';

COMMENT ON COLUMN ml_predictions.daily_prediction_summary.churn_rate_pct IS
    'Percentage of scored customers predicted to churn this batch.';


/* ============================================================
   TABLE: ml_predictions.current_high_risk_customers
   Current batch high risk customers for Metabase outreach dashboard.
   Truncated and rebuilt on every pipeline run so it always reflects
   only the most recent batch. Historical records in customer_predictions.
   ============================================================ */

CREATE TABLE IF NOT EXISTS ml_predictions.current_high_risk_customers (
    id                      BIGSERIAL       NOT NULL,
    customer_id             TEXT            NOT NULL,
    prediction_score        NUMERIC(8, 6)   NOT NULL,
    prediction_confidence   NUMERIC(8, 6)   NOT NULL,
    model_version           TEXT            NOT NULL,
    scoring_date            DATE            NOT NULL,
    risk_tier               TEXT            NOT NULL
                            CHECK (risk_tier IN ('CRITICAL', 'HIGH')),
    created_at              TIMESTAMPTZ     NOT NULL DEFAULT NOW(),

    CONSTRAINT pk_high_risk PRIMARY KEY (id)
);

COMMENT ON TABLE  ml_predictions.current_high_risk_customers IS
    'Current batch high risk customers (score >= 0.75). Rebuilt daily. Used for outreach lists.';

COMMENT ON COLUMN ml_predictions.current_high_risk_customers.risk_tier IS
    'CRITICAL = score >= 0.90. HIGH = score between 0.75 and 0.89.';


/* ============================================================
   TABLE: ml_predictions.batch_run_audit
   Permanent audit log for every pipeline execution.
   Used by data engineers and ML engineers to track pipeline health,
   model drift over time, and batch size changes across runs.
   ============================================================ */

CREATE TABLE IF NOT EXISTS ml_predictions.batch_run_audit (
    run_id                      BIGSERIAL       NOT NULL,
    execution_date              DATE            NOT NULL,
    model_version               TEXT            NOT NULL,
    extracted_feature_count     INTEGER,
    scored_customer_count       INTEGER,
    pipeline_status             TEXT            NOT NULL
                                CHECK (pipeline_status IN ('SUCCESS', 'FAILED', 'PARTIAL')),
    dag_run_id                  TEXT,
    recorded_at                 TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    error_message               TEXT,

    CONSTRAINT pk_batch_run_audit PRIMARY KEY (run_id)
);

COMMENT ON TABLE  ml_predictions.batch_run_audit IS
    'Permanent audit log for every batch pipeline run. Never delete rows from this table.';

COMMENT ON COLUMN ml_predictions.batch_run_audit.model_version IS
    'Version of the model used for this batch. Track across runs to detect model swaps.';


/* ============================================================
   INDEXES
   Chosen to support the most common Metabase query patterns:
   date range lookups, customer lookups, and risk tier filtering.
   ============================================================ */

CREATE INDEX IF NOT EXISTS idx_predictions_scoring_date
    ON ml_predictions.customer_predictions (scoring_date);

CREATE INDEX IF NOT EXISTS idx_predictions_customer_id
    ON ml_predictions.customer_predictions (customer_id);

CREATE INDEX IF NOT EXISTS idx_predictions_label
    ON ml_predictions.customer_predictions (prediction_label);

CREATE INDEX IF NOT EXISTS idx_predictions_score
    ON ml_predictions.customer_predictions (prediction_score DESC);

CREATE INDEX IF NOT EXISTS idx_high_risk_score
    ON ml_predictions.current_high_risk_customers (prediction_score DESC);

CREATE INDEX IF NOT EXISTS idx_high_risk_tier
    ON ml_predictions.current_high_risk_customers (risk_tier);

CREATE INDEX IF NOT EXISTS idx_summary_scoring_date
    ON ml_predictions.daily_prediction_summary (scoring_date DESC);

CREATE INDEX IF NOT EXISTS idx_audit_execution_date
    ON ml_predictions.batch_run_audit (execution_date DESC);

CREATE INDEX IF NOT EXISTS idx_features_updated_at
    ON ml_features.raw_customer_features (feature_updated_at);
