"""Site-aware SVM search to improve validation generalization, not training fit.

Uses only the non-NYU cohort for nested site-grouped CV and model/threshold
selection. NYU is scored once after the search. Feature selection, scaling,
hyperparameters, and decision threshold are all fitted inside each fold.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/results/site_generalization"
OUT.mkdir(exist_ok=True)
SEED = 451

data = np.load(ROOT / "outputs/data/cc200_fmri/dataset.npz", allow_pickle=True)
X = np.tanh(data["X"]).astype("float32")
y = data["y"].astype(int)
site = data["site"].astype(str)
ids = data["sub_id"].astype(int)
dev = np.flatnonzero(site != "NYU")
nyu = np.flatnonzero(site == "NYU")

outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
outer_splits = list(outer_cv.split(X[dev], y[dev], groups=site[dev]))

# Keep feature counts below the available 19,900 edges. Smaller C means a
# smoother/more constrained margin. The comparison stays within fMRI SVMs.
FEATURE_COUNTS = [250, 500, 1000, 2000, 4000, 8000]
GRIDS = {
    "Linear SVM": [
        {"k": k, "C": c} for k in FEATURE_COUNTS
        for c in [0.0001, 0.001, 0.01, 0.1, 1.0]
    ],
    "RBF SVM": [
        {"k": k, "C": c} for k in FEATURE_COUNTS
        for c in [0.001, 0.01, 0.1, 1.0, 10.0]
    ],
}


def build_model(name, cfg):
    clf = (LinearSVC(C=cfg["C"], class_weight="balanced", dual="auto",
                     max_iter=20000, random_state=SEED)
           if name == "Linear SVM" else
           SVC(C=cfg["C"], kernel="rbf", gamma="scale",
               class_weight="balanced"))
    return Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest(score_func=f_classif, k=cfg["k"])),
        ("clf", clf),
    ])


def scores(model, x):
    return np.asarray(model.decision_function(x), dtype=float)


def best_accuracy_threshold(y_true, s):
    # Candidate cutoffs are midpoints between observed scores, plus endpoints.
    unique = np.unique(s)
    if len(unique) > 1:
        candidates = np.r_[-np.inf, (unique[:-1] + unique[1:]) / 2, np.inf]
    else:
        candidates = np.array([-np.inf, np.inf])
    vals = []
    for t in candidates:
        pred = (s >= t).astype(int)
        vals.append((accuracy_score(y_true, pred),
                     balanced_accuracy_score(y_true, pred), -abs(float(t)) if np.isfinite(t) else -np.inf))
    best = max(range(len(vals)), key=lambda i: vals[i])
    return float(candidates[best])


def metrics(y_true, s, threshold):
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "auc": float(roc_auc_score(y_true, s)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def inner_select(name, Xpool, ypool, sitepool, seed, n_splits=3):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(cv.split(Xpool, ypool, groups=sitepool))
    outcomes = []
    for ci, cfg in enumerate(GRIDS[name]):
        oof = np.full(len(ypool), np.nan, dtype=float)
        for tr, va in splits:
            model = build_model(name, cfg)
            model.fit(Xpool[tr], ypool[tr])
            oof[va] = scores(model, Xpool[va])
        valid = np.isfinite(oof)
        cutoff = best_accuracy_threshold(ypool[valid], oof[valid])
        m = metrics(ypool[valid], oof[valid], cutoff)
        outcomes.append({"cfg": cfg, "threshold": cutoff, **m})
    # Select by pooled inner OOF accuracy; balanced accuracy breaks ties.
    best = max(outcomes, key=lambda q: (q["accuracy"], q["balanced_accuracy"], q["auc"]))
    return best, outcomes


all_fold_rows = []
outer_preds = []
for model_name in GRIDS:
    print(f"\n{model_name}: nested site-grouped CV", flush=True)
    for fold_i, (tr_rel, va_rel) in enumerate(outer_splits, 1):
        tr, va = dev[tr_rel], dev[va_rel]
        chosen, inner_results = inner_select(
            model_name, X[tr], y[tr], site[tr], SEED + 100 * fold_i + (model_name == "RBF SVM")
        )
        cfg = chosen["cfg"]
        fitted = build_model(model_name, cfg).fit(X[tr], y[tr])
        cutoff = chosen["threshold"]
        train_score = scores(fitted, X[tr])
        val_score = scores(fitted, X[va])
        mt = metrics(y[tr], train_score, cutoff)
        mv = metrics(y[va], val_score, cutoff)
        all_fold_rows.append({
            "model": model_name, "fold": fold_i, "n_train": len(tr),
            "n_validation": len(va), "training_accuracy": mt["accuracy"],
            "validation_accuracy": mv["accuracy"],
            "validation_balanced_accuracy": mv["balanced_accuracy"],
            "validation_auc": mv["auc"], "validation_sensitivity": mv["sensitivity"],
            "validation_specificity": mv["specificity"], "threshold": cutoff,
            "selected_k": cfg["k"], "selected_C": cfg["C"],
            "inner_accuracy": chosen["accuracy"],
            "inner_balanced_accuracy": chosen["balanced_accuracy"],
            "inner_auc": chosen["auc"],
            "inner_search": json.dumps([
                {k: v for k, v in row.items() if k != "cfg"} | {"cfg": row["cfg"]}
                for row in inner_results
            ]),
        })
        outer_preds.extend({
            "model": model_name, "fold": fold_i, "sub_id": int(ids[idx]),
            "site": site[idx], "y_true": int(y[idx]), "score": float(sc),
            "threshold": cutoff, "y_pred": int(sc >= cutoff),
        } for idx, sc in zip(va, val_score))
        pd.DataFrame(all_fold_rows).to_csv(OUT / "outer_fold_metrics_progress.csv", index=False)
        print(f" fold {fold_i}: train={mt['accuracy']:.3f}, site-val={mv['accuracy']:.3f}, "
              f"AUC={mv['auc']:.3f}, k={cfg['k']}, C={cfg['C']}, cutoff={cutoff:.4g}",
              flush=True)

# Freeze final settings using development sites only, then score NYU once.
final_rows, nyu_preds = [], []
for mi, model_name in enumerate(GRIDS):
    print(f"\n{model_name}: final development-only selection", flush=True)
    chosen, inner_results = inner_select(
        model_name, X[dev], y[dev], site[dev], SEED + 9000 + mi, n_splits=5
    )
    cfg, cutoff = chosen["cfg"], chosen["threshold"]
    fitted = build_model(model_name, cfg).fit(X[dev], y[dev])
    sy = scores(fitted, X[nyu])
    mn = metrics(y[nyu], sy, cutoff)
    final_rows.append({"model": model_name, "selected_k": cfg["k"],
                       "selected_C": cfg["C"], "selected_threshold": cutoff,
                       "inner_oof_accuracy": chosen["accuracy"],
                       "inner_oof_balanced_accuracy": chosen["balanced_accuracy"],
                       "inner_oof_auc": chosen["auc"], **mn})
    nyu_preds.extend({"model": model_name, "sub_id": int(ids[idx]),
                      "site": site[idx], "y_true": int(y[idx]),
                      "score": float(sc), "threshold": cutoff,
                      "y_pred": int(sc >= cutoff)}
                     for idx, sc in zip(nyu, sy))
    import joblib
    joblib.dump({"model": fitted, "threshold": cutoff, "config": cfg,
                 "class_order": ["TD", "ASD"]}, OUT / f"{model_name.lower().replace(' ', '_')}.joblib", compress=3)

fold_df = pd.DataFrame(all_fold_rows)
test_df = pd.DataFrame(final_rows)
fold_df.to_csv(OUT / "outer_fold_metrics.csv", index=False)
pd.DataFrame(outer_preds).to_csv(OUT / "outer_validation_predictions.csv", index=False)
test_df.to_csv(OUT / "nyu_test_metrics.csv", index=False)
pd.DataFrame(nyu_preds).to_csv(OUT / "nyu_test_predictions.csv", index=False)

summary = []
for name, group in fold_df.groupby("model", sort=False):
    test = test_df[test_df.model == name].iloc[0]
    summary.append({
        "model": name,
        "cv_training_accuracy_mean": group.training_accuracy.mean(),
        "cv_validation_accuracy_mean": group.validation_accuracy.mean(),
        "cv_validation_accuracy_sd": group.validation_accuracy.std(ddof=1),
        "cv_validation_balanced_accuracy_mean": group.validation_balanced_accuracy.mean(),
        "cv_validation_auc_mean": group.validation_auc.mean(),
        "nyu_test_accuracy": test.accuracy,
        "nyu_test_balanced_accuracy": test.balanced_accuracy,
        "nyu_test_auc": test.auc,
        "nyu_sensitivity": test.sensitivity,
        "nyu_specificity": test.specificity,
        "final_k": int(test.selected_k), "final_C": float(test.selected_C),
        "final_threshold": float(test.selected_threshold),
    })
summary = pd.DataFrame(summary)
summary.to_csv(OUT / "model_summary.csv", index=False)

protocol = {
    "development_n": int(len(dev)), "nyu_n": int(len(nyu)),
    "nyu_TD": int((y[nyu] == 0).sum()), "nyu_ASD": int((y[nyu] == 1).sum()),
    "outer_validation": "5-fold StratifiedGroupKFold grouped by acquisition site; each non-NYU subject is held out once.",
    "inner_selection": "Grouped site CV selects feature count, SVM C, and decision threshold using only each outer-training fold.",
    "features": "CC200 functional connectivity edges, tanh transformed; StandardScaler and SelectKBest are refit within each fold.",
    "selection_goal": "Maximize pooled inner out-of-fold accuracy; use balanced accuracy and AUC as tie-breakers/diagnostics.",
    "nyu_rule": "All choices are frozen using non-NYU data, then NYU is evaluated once. NYU has been included in earlier project analyses, so it is not a first-look test across the project history.",
    "candidate_models": list(GRIDS), "feature_counts": FEATURE_COUNTS,
    "hyperparameters": "Linear SVM C=[0.0001,0.001,0.01,0.1,1]; RBF SVM C=[0.001,0.01,0.1,1,10].",
}
(OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")

baseline = pd.DataFrame([
    {"model": "Previous RFE-RBF-SVM fMRI", "cv_training_accuracy_mean": 1.0,
     "cv_validation_accuracy_mean": .636814, "cv_validation_accuracy_sd": .038074,
     "nyu_test_accuracy": .765714, "nyu_test_auc": .814800},
    {"model": "Previously tuned linear SVM", "cv_training_accuracy_mean": .932812,
     "cv_validation_accuracy_mean": .666606, "cv_validation_accuracy_sd": .040981,
     "nyu_test_accuracy": .685714, "nyu_test_auc": .792533},
])
baseline.to_csv(OUT / "reference_models.csv", index=False)

print("\nSITE-GENERALIZATION SEARCH RESULTS\n" + summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)
