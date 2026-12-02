"""Test simpler, site-balanced linear SVMs using nested site-grouped CV."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/results/site_weighting"
OUT.mkdir(exist_ok=True)
SEED = 465

d = np.load(ROOT / "outputs/data/cc200_fmri/dataset.npz", allow_pickle=True)
X = np.tanh(d["X"]).astype("float32")
y = d["y"].astype(int)
site = d["site"].astype(str)
ids = d["sub_id"].astype(int)
dev = np.flatnonzero(site != "NYU")
nyu = np.flatnonzero(site == "NYU")
outer = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(
    X[dev], y[dev], groups=site[dev]))

CONFIGS = [{"k": k, "C": c, "site_balance": a}
           for k in [100, 500, 2000]
           for c in [1e-5, 1e-4, 1e-3, 1e-2]
           for a in [0.0, 1.0]]


def make(cfg):
    return Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif, k=cfg["k"])),
        ("clf", LinearSVC(C=cfg["C"], class_weight="balanced", dual="auto",
                          max_iter=20000, random_state=SEED)),
    ])


def weights(groups, exponent):
    if exponent == 0:
        return np.ones(len(groups), dtype=float)
    vals, counts = np.unique(groups, return_counts=True)
    lookup = {v: n for v, n in zip(vals, counts)}
    w = np.array([lookup[g] ** (-exponent) for g in groups], dtype=float)
    return w / w.mean()


def metric(yt, s, t):
    pred = (s >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    return {"accuracy": float(accuracy_score(yt, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(yt, pred)),
            "auc": float(roc_auc_score(yt, s)), "tn": int(tn), "fp": int(fp),
            "fn": int(fn), "tp": int(tp)}


def cutoff_for_accuracy(yt, s):
    u = np.unique(s)
    ts = np.r_[-np.inf, (u[:-1] + u[1:]) / 2, np.inf] if len(u) > 1 else [-np.inf, np.inf]
    options = [(accuracy_score(yt, s >= t), balanced_accuracy_score(yt, s >= t),
                -abs(float(t)) if np.isfinite(t) else -np.inf, float(t)) for t in ts]
    return max(options)[-1]


def select_setting(x, yt, groups, seed, n_splits=3):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(cv.split(x, yt, groups=groups))
    rows = []
    for cfg in CONFIGS:
        oof = np.full(len(yt), np.nan)
        for tr, va in folds:
            model = make(cfg)
            model.fit(x[tr], yt[tr], clf__sample_weight=weights(groups[tr], cfg["site_balance"]))
            oof[va] = model.decision_function(x[va])
        ok = np.isfinite(oof)
        t = cutoff_for_accuracy(yt[ok], oof[ok])
        mm = metric(yt[ok], oof[ok], t)
        rows.append({"config": cfg, "threshold": t, **mm})
    return max(rows, key=lambda r: (r["accuracy"], r["balanced_accuracy"], r["auc"])), rows


fold_rows, val_preds = [], []
for fi, (tr_rel, va_rel) in enumerate(outer, 1):
    tr, va = dev[tr_rel], dev[va_rel]
    chosen, search = select_setting(X[tr], y[tr], site[tr], SEED + fi)
    cfg, threshold = chosen["config"], chosen["threshold"]
    model = make(cfg).fit(X[tr], y[tr], clf__sample_weight=weights(site[tr], cfg["site_balance"]))
    st = model.decision_function(X[tr])
    sv = model.decision_function(X[va])
    mt = metric(y[tr], st, threshold)
    mv = metric(y[va], sv, threshold)
    fold_rows.append({"fold": fi, "n_train": len(tr), "n_validation": len(va),
                      "training_accuracy": mt["accuracy"], "validation_accuracy": mv["accuracy"],
                      "validation_balanced_accuracy": mv["balanced_accuracy"], "validation_auc": mv["auc"],
                      "threshold": threshold, **{f"selected_{k}": v for k, v in cfg.items()},
                      "inner_accuracy": chosen["accuracy"], "inner_auc": chosen["auc"]})
    val_preds.extend({"fold": fi, "sub_id": int(ids[i]), "site": site[i], "y_true": int(y[i]),
                      "score": float(s), "threshold": threshold, "y_pred": int(s >= threshold)}
                     for i, s in zip(va, sv))
    pd.DataFrame(fold_rows).to_csv(OUT / "outer_fold_metrics_progress.csv", index=False)
    print(f"fold {fi}: train={mt['accuracy']:.3f}, site-val={mv['accuracy']:.3f}, "
          f"AUC={mv['auc']:.3f}, config={cfg}", flush=True)

# Final setting is selected from non-NYU sites only. NYU is scored after freeze.
chosen, search = select_setting(X[dev], y[dev], site[dev], SEED + 9000, n_splits=5)
cfg, threshold = chosen["config"], chosen["threshold"]
final_model = make(cfg).fit(X[dev], y[dev], clf__sample_weight=weights(site[dev], cfg["site_balance"]))
sy = final_model.decision_function(X[nyu])
nyu_metrics = metric(y[nyu], sy, threshold)
joblib.dump({"model": final_model, "threshold": threshold, "config": cfg,
             "class_order": ["TD", "ASD"]}, OUT / "site_weighted_linear_svm.joblib", compress=3)

fold = pd.DataFrame(fold_rows)
fold.to_csv(OUT / "outer_fold_metrics.csv", index=False)
pd.DataFrame(val_preds).to_csv(OUT / "outer_validation_predictions.csv", index=False)
pd.DataFrame([{"model": "Site-weighted Linear SVM", **nyu_metrics,
               "selected_config": json.dumps(cfg), "threshold": threshold}]).to_csv(
                   OUT / "nyu_test_metrics.csv", index=False)
pd.DataFrame([{"sub_id": int(ids[i]), "site": site[i], "y_true": int(y[i]),
               "score": float(s), "threshold": threshold, "y_pred": int(s >= threshold)}
              for i, s in zip(nyu, sy)]).to_csv(OUT / "nyu_test_predictions.csv", index=False)
summary = {"model": "Site-weighted Linear SVM",
           "cv_training_accuracy_mean": float(fold.training_accuracy.mean()),
           "cv_validation_accuracy_mean": float(fold.validation_accuracy.mean()),
           "cv_validation_accuracy_sd": float(fold.validation_accuracy.std(ddof=1)),
           "cv_validation_balanced_accuracy_mean": float(fold.validation_balanced_accuracy.mean()),
           "cv_validation_auc_mean": float(fold.validation_auc.mean()),
           "nyu_test_accuracy": nyu_metrics["accuracy"],
           "nyu_test_balanced_accuracy": nyu_metrics["balanced_accuracy"],
           "nyu_test_auc": nyu_metrics["auc"], "selected_config": cfg,
           "threshold": threshold}
pd.DataFrame([summary]).to_csv(OUT / "model_summary.csv", index=False)
(OUT / "protocol.json").write_text(json.dumps({
    "development_n": len(dev), "nyu_n": len(nyu), "nyu_TD": int((y[nyu] == 0).sum()),
    "nyu_ASD": int((y[nyu] == 1).sum()),
    "cv": "Nested five-fold outer validation grouped by site; inner site-grouped folds select feature count, regularization, site weight, and threshold.",
    "site_weighting": "Optional inverse site-size weights, normalized to mean 1; no site weight uses ordinary participant weighting.",
    "nyu": "NYU excluded from all selection and fitting; scored after settings freeze. NYU has appeared in earlier project analyses.",
    "features": "CC200 connectivity; StandardScaler and SelectKBest refit within folds.",
    "grid": CONFIGS,
}, indent=2) + "\n")
print("\nSITE-WEIGHTED RESULTS\n" + pd.DataFrame([summary]).to_string(index=False), flush=True)
