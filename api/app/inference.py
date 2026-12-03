"""Model loading, input validation, and prediction logic for the ABIDE API."""

import io
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "demo_cc200_svm.joblib"

N_ROIS = 200
MIN_TIMEPOINTS = 70


class InputValidationError(ValueError):
    """Raised when an uploaded ROI time-series file is invalid."""


@lru_cache(maxsize=1)
def get_model() -> dict[str, Any]:
    """Load the saved model once and reuse it for later requests."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Saved model file is missing. "
            "Expected models/demo_cc200_svm.joblib."
        )

    return joblib.load(MODEL_PATH)


def model_file_present() -> bool:
    """Return whether the required local model artifact is available."""
    return MODEL_PATH.exists()


def parse_timeseries(text: str) -> np.ndarray:
    """Parse and validate a processed CC200 ROI time-series file."""
    if not text.strip():
        raise InputValidationError("The uploaded file is empty.")

    try:
        timeseries = np.loadtxt(
            io.StringIO(text),
            comments="#",
            dtype=np.float64,
        )
    except ValueError:
        try:
            timeseries = np.loadtxt(
                io.StringIO(text),
                delimiter=",",
                comments="#",
                dtype=np.float64,
            )
        except ValueError as error:
            raise InputValidationError(
                "The file could not be read as a numeric whitespace-delimited "
                "or comma-separated time-series."
            ) from error

    if timeseries.ndim == 1:
        raise InputValidationError(
            "Expected time points in rows and 200 ROI columns; received one row."
        )

    if timeseries.shape[1] != N_ROIS:
        raise InputValidationError(
            f"Expected {N_ROIS} CC200 ROI columns; found {timeseries.shape[1]}."
        )

    if timeseries.shape[0] < MIN_TIMEPOINTS:
        raise InputValidationError(
            f"Only {timeseries.shape[0]} time points found; "
            f"at least {MIN_TIMEPOINTS} are required."
        )

    if not np.isfinite(timeseries).all():
        raise InputValidationError(
            "The file contains missing or non-numeric values."
        )

    non_constant_fraction = (np.std(timeseries, axis=0) > 1e-6).mean()
    if non_constant_fraction < 0.95:
        raise InputValidationError(
            "At least 95% of ROI columns must have non-constant values."
        )

    return timeseries


def predict_from_text(text: str) -> dict[str, str | float | int]:
    """Return an ASD-like/TD-like research estimate for valid input text."""
    timeseries = parse_timeseries(text)

    correlation_matrix = np.corrcoef(timeseries, rowvar=False)
    lower_triangle = np.tril_indices(N_ROIS, k=-1)

    features = np.nan_to_num(
        correlation_matrix[lower_triangle],
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).reshape(1, -1)

    model = get_model()
    probability_model = model["probability_model"]

    probabilities = probability_model.predict_proba(features)[0]
    asd_index = int(np.flatnonzero(probability_model.classes_ == 1)[0])

    probability_asd = float(probabilities[asd_index])
    probability_td = 1.0 - probability_asd

    prediction = (
        "ASD-like pattern"
        if probability_asd >= 0.5
        else "typical-development-like pattern (TD)"
    )

    return {
        "prediction": prediction,
        "probability_asd": probability_asd,
        "probability_td": probability_td,
        "n_timepoints": int(timeseries.shape[0]),
        "n_rois": int(timeseries.shape[1]),
        "note": (
            "Calibrated model estimates; not a diagnosis or an "
            "individual clinical probability."
        ),
    }