"""
================================================================================
  FILE        : scripts/model_scoring.py
  PURPOSE     : ML Model Batch Scoring Script
  DESCRIPTION : Loads a trained scikit-learn model from disk, applies it to the
                clean normalized feature matrix produced by data_cleaning.py,
                and writes a predictions CSV containing customer IDs, churn
                probability scores, binary prediction labels, model version,
                and scoring timestamps.
                This script is model framework agnostic. Any scikit-learn
                compatible model serialized with joblib can be swapped in by
                updating the MODEL_PATH Airflow Variable without code changes.
  AUTHOR      : Data Engineering and ML Portfolio Sample
  PYTHON      : 3.10 and above
  USAGE       : python model_scoring.py --features clean.csv
                                        --model model.pkl
                                        --output predictions.csv
================================================================================
"""

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ==============================================================================
# LOGGING SETUP
# ==============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("model_scoring.log", mode="a"),
    ],
)
log = logging.getLogger(__name__)


# ==============================================================================
# CONSTANTS
# ==============================================================================

ID_COLUMN              = "customer_id"
# Probability threshold above which a customer is labeled as predicted churn
CHURN_PROBABILITY_THRESHOLD = 0.50

# Columns to exclude from the feature matrix passed to the model.
# These are metadata columns that should not be used as model inputs.
NON_FEATURE_COLUMNS = [
    "customer_id",
    "feature_updated_at",
]


# ==============================================================================
# MODEL LOADING
# ==============================================================================

def load_model(model_path: str):
    """
    Load a serialized scikit-learn compatible model from disk using joblib.

    Parameters
    ----------
    model_path : str
        Path to the serialized model file (typically a .pkl file).

    Returns
    -------
    object
        The deserialized model object. Must implement predict_proba().

    Raises
    ------
    FileNotFoundError
        If the model file does not exist at the given path.
    AttributeError
        If the loaded object does not implement predict_proba, which is
        required for generating calibrated probability scores.
    """

    log.info(f"MODEL LOAD  Loading model from: {model_path}")

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model file not found at: {model_path}. "
            "Confirm the model path is correct and the model has been trained and saved."
        )

    model = joblib.load(model_path)

    if not hasattr(model, "predict_proba"):
        raise AttributeError(
            f"Loaded model of type '{type(model).__name__}' does not implement "
            "predict_proba(). This pipeline requires a model that outputs "
            "calibrated probabilities, not just class labels."
        )

    # Extract model version from metadata if available.
    # Models trained with the training script embed a version string as an attribute.
    model_version = getattr(model, "model_version", "UNKNOWN")
    log.info(
        f"MODEL LOAD  Successfully loaded model. "
        f"Type: {type(model).__name__} | Version: {model_version}"
    )

    return model, model_version


# ==============================================================================
# FEATURE MATRIX PREPARATION
# ==============================================================================

def prepare_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separate the customer ID column from the feature matrix.

    Returns the IDs for later joining and the feature matrix for scoring.
    Only columns present in the cleaned feature set that are not in
    NON_FEATURE_COLUMNS are included in the matrix.

    Parameters
    ----------
    df : pd.DataFrame
        Clean normalized features DataFrame from the cleaning script.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (ids_df, feature_matrix_df)
        ids_df contains only the customer_id column.
        feature_matrix_df contains all numeric feature columns.
    """

    log.info("FEATURE PREP  Preparing feature matrix for scoring")

    if ID_COLUMN not in df.columns:
        raise ValueError(
            f"ID column '{ID_COLUMN}' not found in feature data. "
            "Cannot associate predictions with customers."
        )

    ids_df = df[[ID_COLUMN]].copy()

    feature_cols = [
        c for c in df.columns
        if c not in NON_FEATURE_COLUMNS
    ]

    if not feature_cols:
        raise ValueError(
            "No feature columns found after removing non feature columns. "
            "Check the NON_FEATURE_COLUMNS list and the input CSV structure."
        )

    feature_matrix = df[feature_cols].copy()

    # Ensure all feature values are finite numeric. NaN or inf values would
    # produce NaN prediction scores that pass silently through some models.
    nan_counts = feature_matrix.isnull().sum().sum()
    if nan_counts > 0:
        log.warning(
            f"FEATURE PREP  {nan_counts} null values found in feature matrix. "
            "These should have been imputed in the cleaning step. "
            "Filling remaining nulls with 0 as a safety fallback."
        )
        feature_matrix = feature_matrix.fillna(0)

    inf_mask = np.isinf(feature_matrix.values)
    if inf_mask.any():
        inf_count = inf_mask.sum()
        log.warning(
            f"FEATURE PREP  {inf_count} infinite values found in feature matrix. "
            "Replacing with column maximum finite values."
        )
        feature_matrix = feature_matrix.replace([np.inf, np.inf * -1], np.nan).fillna(0)

    log.info(
        f"FEATURE PREP  Matrix ready. "
        f"Rows: {len(feature_matrix)} | Feature columns: {len(feature_cols)}"
    )

    return ids_df, feature_matrix


# ==============================================================================
# BATCH SCORING
# ==============================================================================

def score_batch(
    model,
    model_version: str,
    ids_df: pd.DataFrame,
    feature_matrix: pd.DataFrame,
) -> pd.DataFrame:
    """
    Apply the model to the feature matrix and produce a predictions DataFrame.

    For each customer, the model outputs:
      prediction_score    : Probability of churn (float between 0.0 and 1.0)
      prediction_label    : Binary churn label (1 = predicted churn, 0 = retained)
      prediction_confidence: Absolute distance from 0.5 threshold (0 to 0.5)
      model_version       : Version string from the model metadata
      scored_at           : UTC timestamp of this scoring run

    Parameters
    ----------
    model : sklearn compatible model
        Trained model implementing predict_proba.
    model_version : str
        Version identifier extracted from the model file.
    ids_df : pd.DataFrame
        Customer ID column DataFrame.
    feature_matrix : pd.DataFrame
        Normalized feature matrix aligned with ids_df by row index.

    Returns
    -------
    pd.DataFrame
        Predictions DataFrame with one row per customer.
    """

    log.info(f"SCORE  Running batch scoring on {len(feature_matrix)} customers")

    # predict_proba returns shape (n_samples, n_classes).
    # Column index 1 is the probability of the positive class (churn = 1).
    probabilities = model.predict_proba(feature_matrix)[:, 1]

    scored_at = datetime.now(timezone.utc).isoformat()

    predictions_df = pd.DataFrame({
        "customer_id"           : ids_df[ID_COLUMN].values,
        "prediction_score"      : np.round(probabilities, 6),
        "prediction_label"      : (probabilities >= CHURN_PROBABILITY_THRESHOLD).astype(int),
        "prediction_confidence" : np.round(np.abs(probabilities - 0.5), 6),
        "model_version"         : model_version,
        "scored_at"             : scored_at,
    })

    predicted_churn   = predictions_df["prediction_label"].sum()
    predicted_retain  = len(predictions_df) - predicted_churn
    avg_score         = predictions_df["prediction_score"].mean()

    log.info(
        f"SCORE  Complete. "
        f"Total scored: {len(predictions_df)} | "
        f"Predicted churn: {predicted_churn} ({predicted_churn/len(predictions_df):.1%}) | "
        f"Predicted retained: {predicted_retain} | "
        f"Avg probability: {avg_score:.4f}"
    )

    return predictions_df


# ==============================================================================
# MAIN SCORING PIPELINE
# ==============================================================================

def run_scoring_pipeline(
    features_path: str,
    model_path: str,
    output_path: str,
) -> dict:
    """
    Execute the full batch scoring pipeline.

    Parameters
    ----------
    features_path : str
        Path to the clean normalized features CSV.
    model_path : str
        Path to the serialized model file.
    output_path : str
        Path where the predictions CSV will be written.

    Returns
    -------
    dict
        Run summary with counts and model version details.
    """

    log.info("=" * 72)
    log.info(f"PIPELINE  Starting batch scoring")
    log.info(f"PIPELINE  Features : {features_path}")
    log.info(f"PIPELINE  Model    : {model_path}")
    log.info(f"PIPELINE  Output   : {output_path}")
    log.info("=" * 72)

    log.info(f"SCORING  Loading clean features from: {features_path}")
    if not Path(features_path).exists():
        raise FileNotFoundError(
            f"Features file not found: {features_path}. "
            "Confirm the data cleaning step completed successfully."
        )

    clean_df = pd.read_csv(features_path)
    log.info(f"SCORING  Loaded {len(clean_df)} clean feature rows")

    model, model_version = load_model(model_path)
    ids_df, feature_matrix = prepare_feature_matrix(clean_df)
    predictions_df = score_batch(model, model_version, ids_df, feature_matrix)

    predictions_df.to_csv(output_path, index=False)
    log.info(f"SCORING  Predictions written to: {output_path}")

    report = {
        "features_path"    : features_path,
        "model_path"       : model_path,
        "output_path"      : output_path,
        "model_version"    : model_version,
        "total_scored"     : len(predictions_df),
        "predicted_churn"  : int(predictions_df["prediction_label"].sum()),
        "avg_churn_score"  : float(round(predictions_df["prediction_score"].mean(), 4)),
    }

    log.info(f"PIPELINE  Run summary: {report}")
    log.info("=" * 72)
    return report


# ==============================================================================
# ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run batch ML scoring and write predictions to CSV"
    )
    parser.add_argument("--features", required=True, help="Path to clean features CSV")
    parser.add_argument("--model",    required=True, help="Path to serialized model file")
    parser.add_argument("--output",   required=True, help="Path to write predictions CSV")
    args = parser.parse_args()

    run_scoring_pipeline(args.features, args.model, args.output)
