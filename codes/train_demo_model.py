"""Train a user-facing fMRI demo model while holding NYU completely out.

The app model is a fold-safe RFE + RBF-SVM trained on all matched ABIDE I
sites except NYU. It accepts CPAC CC200 ROI time series for inference.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import RFE
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
FMRI_PATH = ROOT / "outputs/data/cc200_fmri/dataset.npz"
T1_PATH = ROOT / "outputs/data/cc200_t1/dataset.npz"
MODEL_PATH = ROOT / "models/demo_cc200_svm.joblib"
OUT_DIR = ROOT / "outputs/results/gui_demo"
HELD_OUT_SITE = "NYU"
K = 4000
N_ROIS = 200


def main():
    f = np.load(FMRI_PATH, allow_pickle=True)
    t = np.load(T1_PATH, allow_pickle=True)
    t_ids = set(map(int, t["sub_id"]))
    matched = np.asarray([int(s) in t_ids for s in f["sub_id"]])
    X, y, site, ids = (np.tanh(f["X"][matched]).astype(np.float32),
                       f["y"][matched].astype(int),
                       f["site"][matched].astype(str),
                       f["sub_id"][matched])
    tr, te = site != HELD_OUT_SITE, site == HELD_OUT_SITE
    if not te.any():
        raise RuntimeError(f"No {HELD_OUT_SITE} cohort found")
    # Calibrate the SVM within the training sites only. The scaler and supervised
    # feature selector are inside the CV pipeline so each calibration fold learns
    # them using only that fold's training participants.
    base_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("selector", RFE(RidgeClassifier(solver="lsqr"),
                         n_features_to_select=K, step=0.5)),
        ("classifier", SVC(C=1.0, kernel="rbf", gamma="scale")),
    ])
    calibrated = CalibratedClassifierCV(
        estimator=base_pipeline,
        method="sigmoid",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        ensemble=False,
    )
    calibrated.fit(X[tr], y[tr])
    asd_index = int(np.flatnonzero(calibrated.classes_ == 1)[0])
    probabilities = calibrated.predict_proba(X[te])
    p_asd = probabilities[:, asd_index]
    pred = p_asd >= 0.5
    pipeline = {"probability_model": calibrated,
                "n_rois": N_ROIS, "n_edges": N_ROIS * (N_ROIS - 1) // 2,
                "feature_order": "nilearn ConnectivityMeasure: strict lower triangle, row-major",
                "input_type": "processed CPAC filt_noglobal CC200 ROI time series",
                "positive_class": "ASD", "negative_class": "TD",
                "training_excluded_site": HELD_OUT_SITE, "n_train": int(tr.sum()),
                "n_selected_edges": K, "probability_calibration": "sigmoid calibration with 5-fold CV on training sites only",
                "probability_threshold": 0.5}

    # Held-out-site check. NYU labels are accessed only after fitting to score.
    metrics = {"held_out_site": HELD_OUT_SITE, "n_train": int(tr.sum()),
               "n_held_out": int(te.sum()), "n_asd": int(y[te].sum()),
               "n_td": int((y[te] == 0).sum()),
               "accuracy": float(accuracy_score(y[te], pred)),
               "balanced_accuracy": float(balanced_accuracy_score(y[te], pred)),
               "auc": float(roc_auc_score(y[te], p_asd)),
               "brier_score": float(brier_score_loss(y[te], p_asd)),
               "sensitivity": float(((pred & (y[te] == 1)).sum()) / (y[te] == 1).sum()),
               "specificity": float((((~pred) & (y[te] == 0)).sum()) / (y[te] == 0).sum()),
               "classifier": "RBF-SVM C=1 gamma=scale; fold-wise Ridge RFE 4000 features",
               "probability_calibration": "Sigmoid calibration with 5-fold CV using only the 814 non-NYU training participants; feature selection and scaling are refit inside each fold.",
               "note": "One-site holdout for the GUI demonstration; this is a single site, not the pooled 20-site LOSO score. Percentages are calibrated model estimates, not clinical probabilities."}

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH, compress=3)
    pd.DataFrame({"sub_id": ids[te], "site": site[te], "y": y[te],
                  "probability_asd": p_asd,
                  "probability_td": 1.0 - p_asd,
                  "prediction": pred.astype(int)}).to_csv(
                      OUT_DIR / "nyu_holdout_predictions.csv", index=False)
    (OUT_DIR / "nyu_holdout_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Saved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
