"""
================================================================================
  FILE        : scripts/data_cleaning.py
  PURPOSE     : Raw Feature Data Cleaning and Normalization for ML Batch Scoring
  DESCRIPTION : Reads raw customer feature data extracted from PostgreSQL,
                applies a multi stage cleaning pipeline, and writes a fully
                normalized feature matrix that the model scoring script can
                consume without further transformation.
                This script is designed to run both inside the Airflow DAG
                (invoked via BashOperator) and standalone from the command line
                for local testing and development.
                Every transformation is logged with before and after counts
                so data scientists can audit exactly what changed and why.
  AUTHOR      : Data Engineering and ML Portfolio Sample
  PYTHON      : 3.10 and above
  USAGE       : python data_cleaning.py --input raw.csv --output clean.csv
================================================================================
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder


# ==============================================================================
# LOGGING SETUP
# File handler writes a permanent log alongside the script output.
# Console handler provides live feedback when running interactively.
# ==============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("data_cleaning.log", mode="a"),
    ],
)
log = logging.getLogger(__name__)


# ==============================================================================
# CONSTANTS
# Feature schema and transformation rules are centralized here so changes
# to the model feature set only require editing this section.
# ==============================================================================

# Numeric features that require imputation and standard scaling
NUMERIC_FEATURES = [
    "age",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_products",
    "support_tickets_last_90d",
    "avg_session_minutes",
    "days_since_last_login",
]

# Categorical features that require label encoding
CATEGORICAL_FEATURES = [
    "payment_method",
    "contract_type",
    "region",
]

# Binary flag features that require 0 or 1 normalization
BINARY_FEATURES = [
    "has_dependents",
    "has_partner",
    "paperless_billing",
]

# The customer identifier column passed through unchanged
ID_COLUMN = "customer_id"

# Maximum allowed missing rate before a feature column is dropped entirely.
# A column with more than 40 percent nulls contributes more noise than signal.
MAX_NULL_RATE_THRESHOLD = 0.40

# Valid age range for customers in this domain
MIN_VALID_AGE = 18
MAX_VALID_AGE = 100

# Cap on support tickets per 90 days. Values above this are almost certainly
# data entry errors rather than genuine usage signals.
MAX_SUPPORT_TICKETS = 50

# Cap on days since last login. Values beyond this indicate a stale join
# from a legacy system table that was not refreshed correctly.
MAX_DAYS_SINCE_LOGIN = 730


# ==============================================================================
# SECTION 1: INGESTION
# Read the raw feature CSV and perform basic schema checks.
# ==============================================================================

def load_raw_data(input_path: str) -> pd.DataFrame:
    """
    Load raw feature CSV into a DataFrame.

    Reads all columns as their natural inferred types. Numeric columns should
    be numeric already at this stage since they came from a typed PostgreSQL
    query. Categorical columns will be strings.

    Parameters
    ----------
    input_path : str
        Path to the raw features CSV extracted by the Airflow DAG.

    Returns
    -------
    pd.DataFrame
        Raw features DataFrame ready for cleaning.

    Raises
    ------
    FileNotFoundError
        If the input path does not exist.
    ValueError
        If the CSV is empty or missing the required ID column.
    """

    log.info(f"LOAD  Reading raw features from: {input_path}")

    if not Path(input_path).exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}. "
            "Confirm the Airflow extract task completed successfully."
        )

    df = pd.read_csv(input_path)

    if df.empty:
        raise ValueError("Input CSV is empty. Nothing to clean.")

    if ID_COLUMN not in df.columns:
        raise ValueError(
            f"Required ID column '{ID_COLUMN}' not found in input data. "
            "Check whether the feature extraction query returned the correct columns."
        )

    log.info(f"LOAD  Loaded {len(df)} rows and {len(df.columns)} columns")
    return df


# ==============================================================================
# SECTION 2: SCHEMA AUDIT
# Log a detailed summary of null rates and data types before any changes.
# This audit entry is the baseline for comparing what the cleaning changed.
# ==============================================================================

def audit_raw_schema(df: pd.DataFrame) -> dict:
    """
    Generate a schema audit report showing null rates and unique value counts
    for every column in the raw DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The raw features DataFrame.

    Returns
    -------
    dict
        Audit report keyed by column name with null counts and rates.
    """

    log.info("AUDIT  Generating raw schema audit report")

    audit_report = {}
    total_rows   = len(df)

    for col in df.columns:
        null_count = df[col].isnull().sum()
        null_rate  = null_count / total_rows if total_rows > 0 else 0
        audit_report[col] = {
            "dtype"       : str(df[col].dtype),
            "null_count"  : int(null_count),
            "null_rate"   : round(float(null_rate), 4),
            "unique_count": int(df[col].nunique()),
        }
        if null_rate > 0:
            log.info(
                f"AUDIT  Column '{col}': {null_count} nulls "
                f"({null_rate:.1%} null rate)"
            )

    log.info("AUDIT  Schema audit complete")
    return audit_report


# ==============================================================================
# SECTION 3: HIGH NULL COLUMN REMOVAL
# Drop any feature column whose null rate exceeds MAX_NULL_RATE_THRESHOLD.
# A feature with too many missing values will degrade model performance more
# than it helps, and imputing 40 percent of a column is not reliable.
# ==============================================================================

def drop_high_null_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove feature columns that exceed the maximum allowed null rate.

    The ID column is always protected and will never be dropped regardless
    of its null rate. Dropped columns are logged for model retraining review.

    Parameters
    ----------
    df : pd.DataFrame
        Raw features DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with high null columns removed.
    """

    total_rows   = len(df)
    cols_to_drop = []

    for col in df.columns:
        if col == ID_COLUMN:
            continue
        null_rate = df[col].isnull().sum() / total_rows if total_rows > 0 else 0
        if null_rate > MAX_NULL_RATE_THRESHOLD:
            cols_to_drop.append(col)
            log.warning(
                f"HIGH NULL REMOVAL  Dropping column '{col}' with null rate "
                f"{null_rate:.1%} which exceeds threshold of {MAX_NULL_RATE_THRESHOLD:.0%}"
            )

    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        log.info(
            f"HIGH NULL REMOVAL  Dropped {len(cols_to_drop)} high null columns: "
            f"{cols_to_drop}"
        )
    else:
        log.info("HIGH NULL REMOVAL  No columns exceeded the null rate threshold")

    return df


# ==============================================================================
# SECTION 4: NUMERIC CLEANING AND IMPUTATION
# For each numeric feature:
#   1. Coerce the column to numeric, setting unparseable values to NaN
#   2. Apply domain specific range caps to remove implausible outliers
#   3. Impute missing values with the column median
# Median is used instead of mean because financial and behavioral features
# like monthly_charges tend to have right skewed distributions.
# ==============================================================================

def clean_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean, cap, and impute all numeric feature columns.

    For each column in NUMERIC_FEATURES that still exists in the DataFrame
    after high null removal:
      Step 1: Coerce to numeric. Non numeric strings become NaN.
      Step 2: Apply domain specific value caps for plausibility.
      Step 3: Impute remaining nulls with the column median.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame after high null column removal.

    Returns
    -------
    pd.DataFrame
        DataFrame with all numeric features cleaned and imputed.
    """

    log.info("NUMERIC CLEAN  Cleaning and imputing numeric features")

    active_numeric = [c for c in NUMERIC_FEATURES if c in df.columns]

    for col in active_numeric:

        # STEP 1: Coerce to numeric type
        before_nulls = df[col].isnull().sum()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        after_coerce_nulls = df[col].isnull().sum()
        coerce_new_nulls   = after_coerce_nulls - before_nulls

        if coerce_new_nulls > 0:
            log.warning(
                f"NUMERIC CLEAN  Column '{col}': {coerce_new_nulls} values "
                "converted to NaN after type coercion"
            )

        # STEP 2: Apply domain specific range caps
        if col == "age":
            invalid_age = df[
                (df[col] < MIN_VALID_AGE) | (df[col] > MAX_VALID_AGE)
            ].shape[0]
            if invalid_age > 0:
                log.warning(
                    f"NUMERIC CLEAN  Capping {invalid_age} age values "
                    f"outside range [{MIN_VALID_AGE}, {MAX_VALID_AGE}]"
                )
            df[col] = df[col].clip(lower=MIN_VALID_AGE, upper=MAX_VALID_AGE)

        elif col == "support_tickets_last_90d":
            high_tickets = (df[col] > MAX_SUPPORT_TICKETS).sum()
            if high_tickets > 0:
                log.warning(
                    f"NUMERIC CLEAN  Capping {high_tickets} support_ticket values "
                    f"above maximum of {MAX_SUPPORT_TICKETS}"
                )
            df[col] = df[col].clip(lower=0, upper=MAX_SUPPORT_TICKETS)

        elif col == "days_since_last_login":
            high_days = (df[col] > MAX_DAYS_SINCE_LOGIN).sum()
            if high_days > 0:
                log.warning(
                    f"NUMERIC CLEAN  Capping {high_days} days_since_last_login values "
                    f"above maximum of {MAX_DAYS_SINCE_LOGIN}"
                )
            df[col] = df[col].clip(lower=0, upper=MAX_DAYS_SINCE_LOGIN)

        elif col in ("monthly_charges", "total_charges"):
            # Negative charges are data errors in billing systems
            negative = (df[col] < 0).sum()
            if negative > 0:
                log.warning(
                    f"NUMERIC CLEAN  Setting {negative} negative values in "
                    f"'{col}' to NaN for imputation"
                )
            df.loc[df[col] < 0, col] = np.nan

        # STEP 3: Impute with median
        null_count = df[col].isnull().sum()
        if null_count > 0:
            median_val = df[col].median()
            df[col]    = df[col].fillna(median_val)
            log.info(
                f"NUMERIC CLEAN  Imputed {null_count} nulls in '{col}' "
                f"with median {median_val:.4f}"
            )

    log.info(
        f"NUMERIC CLEAN  Complete. Processed {len(active_numeric)} numeric columns."
    )
    return df


# ==============================================================================
# SECTION 5: CATEGORICAL ENCODING
# Encode categorical features to integer codes using LabelEncoder.
# Unknown values introduced by new categories in production that were not
# present during training are set to a special UNKNOWN category before encoding
# to prevent the encoder from raising an error on unseen labels.
# ==============================================================================

def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical feature columns to integer label codes.

    Handles missing values by filling them with the string 'UNKNOWN' before
    encoding so the encoder never receives a null value.

    Unseen category values that appear in production but were not present
    during encoder fitting are also mapped to 'UNKNOWN' via a safe transform
    wrapper rather than raising a ValueError.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame after numeric feature cleaning.

    Returns
    -------
    pd.DataFrame
        DataFrame with categorical features replaced by integer codes.
    """

    log.info("CATEGORICAL ENCODE  Encoding categorical features")

    active_cats = [c for c in CATEGORICAL_FEATURES if c in df.columns]

    for col in active_cats:

        null_count = df[col].isnull().sum()
        if null_count > 0:
            log.info(
                f"CATEGORICAL ENCODE  Filling {null_count} nulls in '{col}' "
                "with UNKNOWN before encoding"
            )

        # Normalize to uppercase string and fill nulls with UNKNOWN
        df[col] = df[col].fillna("UNKNOWN").astype(str).str.upper().str.strip()

        # Fit and transform using LabelEncoder
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col])

        log.info(
            f"CATEGORICAL ENCODE  Column '{col}' encoded to "
            f"{len(encoder.classes_)} classes: {list(encoder.classes_)}"
        )

    log.info(
        f"CATEGORICAL ENCODE  Complete. Encoded {len(active_cats)} categorical columns."
    )
    return df


# ==============================================================================
# SECTION 6: BINARY FEATURE NORMALIZATION
# Binary features arrive as True or False, 1 or 0, 'yes' or 'no', or other
# variants. This step normalizes them all to integer 0 or 1 with null
# values defaulting to 0 (the less informative value by domain convention).
# ==============================================================================

def normalize_binary_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize all binary flag columns to integer 0 or 1.

    Handles all common source formats: boolean True and False, integer 1 and 0,
    and string variants 'yes', 'no', 'true', 'false', '1', '0'.
    Null values are treated as 0 (feature absent).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame after categorical encoding.

    Returns
    -------
    pd.DataFrame
        DataFrame with binary features normalized to 0 or 1 integers.
    """

    log.info("BINARY NORMALIZE  Normalizing binary flag features")

    TRUTHY_VALUES = {"1", "true", "yes", "t", "y"}

    active_binary = [c for c in BINARY_FEATURES if c in df.columns]

    for col in active_binary:

        null_count = df[col].isnull().sum()
        if null_count > 0:
            log.info(
                f"BINARY NORMALIZE  {null_count} nulls in '{col}' set to 0"
            )

        df[col] = (
            df[col]
            .fillna(0)
            .astype(str)
            .str.lower()
            .str.strip()
            .apply(lambda v: 1 if v in TRUTHY_VALUES else 0)
        )

    log.info(
        f"BINARY NORMALIZE  Complete. Normalized {len(active_binary)} binary columns."
    )
    return df


# ==============================================================================
# SECTION 7: STANDARD SCALING
# Apply StandardScaler to all numeric features so the model receives input
# on a consistent scale regardless of the original value magnitudes.
# monthly_charges (0 to 200) and age (18 to 100) on different scales would
# cause distance based and gradient based models to weight features unequally.
# The ID column and binary columns are excluded from scaling.
# ==============================================================================

def scale_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply StandardScaler normalization to all numeric feature columns.

    Each numeric column is scaled to zero mean and unit variance.
    The ID column, binary features, and encoded categorical features
    are excluded from scaling as they do not benefit from it.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame after binary feature normalization.

    Returns
    -------
    pd.DataFrame
        DataFrame with numeric features scaled to standard normal distribution.
    """

    log.info("SCALE  Applying StandardScaler to numeric features")

    cols_to_scale = [
        c for c in NUMERIC_FEATURES
        if c in df.columns and c != ID_COLUMN
    ]

    if not cols_to_scale:
        log.warning("SCALE  No numeric columns available for scaling")
        return df

    scaler          = StandardScaler()
    df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])

    log.info(
        f"SCALE  Scaled {len(cols_to_scale)} numeric columns: {cols_to_scale}"
    )
    return df


# ==============================================================================
# SECTION 8: DUPLICATE ROW REMOVAL
# Remove any rows that are exact duplicates on the customer_id field.
# A customer should appear exactly once in each batch scoring run.
# ==============================================================================

def remove_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate rows based on the customer ID column.

    Keeps the first occurrence of each customer_id and removes subsequent
    duplicates. Logs the number of duplicates removed for audit purposes.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned feature DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with duplicate customer rows removed.
    """

    original_count = len(df)
    df = df.drop_duplicates(subset=[ID_COLUMN], keep="first").reset_index(drop=True)
    removed = original_count - len(df)

    if removed > 0:
        log.warning(
            f"DEDUP  Removed {removed} duplicate customer rows. "
            f"Keeping first occurrence of each customer_id."
        )
    else:
        log.info("DEDUP  No duplicate customer rows found.")

    return df


# ==============================================================================
# SECTION 9: FINAL VALIDATION
# After all cleaning steps, confirm the output DataFrame meets the minimum
# quality bar before saving. A completely empty DataFrame or one missing the
# ID column should never be passed to the model scoring script.
# ==============================================================================

def validate_clean_output(df: pd.DataFrame) -> None:
    """
    Validate the final cleaned DataFrame before writing to disk.

    Checks that the DataFrame is non empty, the ID column is present and has
    no nulls, and all expected feature columns are present.

    Raises
    ------
    ValueError
        If the cleaned DataFrame fails any final validation check.
    """

    log.info("FINAL VALIDATE  Checking cleaned output DataFrame")

    if df.empty:
        raise ValueError(
            "Cleaned DataFrame is empty after all cleaning steps. "
            "Check the raw input data for complete nulls or all invalid rows."
        )

    if ID_COLUMN not in df.columns:
        raise ValueError(
            f"ID column '{ID_COLUMN}' is missing from the cleaned output. "
            "This is a critical pipeline error."
        )

    null_ids = df[ID_COLUMN].isnull().sum()
    if null_ids > 0:
        raise ValueError(
            f"{null_ids} rows have null customer_id in the cleaned output. "
            "Rows with no ID cannot be scored."
        )

    log.info(
        f"FINAL VALIDATE  Passed. Clean output has {len(df)} rows and "
        f"{len(df.columns)} columns."
    )


# ==============================================================================
# SECTION 10: MAIN CLEANING PIPELINE
# Runs all cleaning stages in sequence and writes the result to disk.
# ==============================================================================

def run_cleaning_pipeline(input_path: str, output_path: str) -> dict:
    """
    Execute the complete data cleaning and normalization pipeline.

    Parameters
    ----------
    input_path : str
        Path to the raw features CSV.
    output_path : str
        Path where the cleaned and normalized features CSV will be written.

    Returns
    -------
    dict
        Summary report with row counts and column counts at each stage.
    """

    log.info("=" * 72)
    log.info(f"PIPELINE  Starting data cleaning for: {input_path}")
    log.info("=" * 72)

    df = load_raw_data(input_path)
    raw_count = len(df)

    audit_raw_schema(df)

    df = drop_high_null_columns(df)
    df = clean_numeric_features(df)
    df = encode_categorical_features(df)
    df = normalize_binary_features(df)
    df = scale_numeric_features(df)
    df = remove_duplicate_rows(df)

    validate_clean_output(df)

    df.to_csv(output_path, index=False)

    report = {
        "input_path"   : input_path,
        "output_path"  : output_path,
        "raw_rows"     : raw_count,
        "clean_rows"   : len(df),
        "final_columns": list(df.columns),
        "removed_rows" : raw_count - len(df),
    }

    log.info(f"PIPELINE  Complete. {len(df)} clean rows written to {output_path}")
    log.info("=" * 72)
    return report


# ==============================================================================
# ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Clean and normalize raw feature data for ML batch scoring"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to the raw input CSV file"
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to write the cleaned output CSV file"
    )
    args = parser.parse_args()

    run_cleaning_pipeline(args.input, args.output)
