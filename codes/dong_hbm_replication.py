"""Fold-safe reproduction of Dong et al.'s CC200/FreeSurfer RFE+SVM baseline.

The paper-matched split distributes each site-by-diagnosis stratum across five
folds. A separate LOSO mode evaluates unseen acquisition sites. Feature scaling
and ridge-RFE are fitted independently inside each training fold.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def site_stratified_folds(site, y, n_splits=5, seed=0):
    """Spread every site/diagnosis stratum over folds, as in the paper's setup."""
    rng = np.random.default_rng(seed)
    fold_parts = [[] for _ in range(n_splits)]
    strata = pd.Series([f"{s}::{int(label)}" for s, label in zip(site, y)])
    for _, idx in strata.groupby(strata, sort=True).groups.items():
        idx = np.asarray(list(idx), dtype=int)
        rng.shuffle(idx)
        for fold, part in enumerate(np.array_split(idx, n_splits)):
            if len(part):
                fold_parts[fold].append(part)
    all_idx = np.arange(len(y))
    for parts in fold_parts:
        te = np.sort(np.concatenate(parts))
        mask = np.ones(len(y), dtype=bool)
        mask[te] = False
        yield np.flatnonzero(mask), te


def get_splits(site, y, mode, seed):
    if mode == "site_stratified_5fold":
        return list(site_stratified_folds(site, y, 5, seed))
    return list(LeaveOneGroupOut().split(np.zeros((len(y), 1)), y, site))


def fit_fold(Xf, Xt, y, tr, te, modality, k_fmri, k_t1):
    """Train per-fold scalers, RFE and SVM; return held-out decision scores."""
    scaler_f = scaler_t = selector_f = selector_t = None
    selected_train, selected_test = [], []
    selected_counts = {}
    if modality in ("fmri", "fusion"):
        scaler_f = StandardScaler().fit(Xf[tr])
        a, b = scaler_f.transform(Xf[tr]), scaler_f.transform(Xf[te])
        selector_f = RFE(RidgeClassifier(solver="lsqr"), n_features_to_select=k_fmri,
                         step=0.5, importance_getter="auto")
        selector_f.fit(a, y[tr])
        selected_train.append(selector_f.transform(a))
        selected_test.append(selector_f.transform(b))
        selected_counts["fmri"] = int(selector_f.support_.sum())
    if modality in ("t1", "fusion"):
        scaler_t = StandardScaler().fit(Xt[tr])
        a, b = scaler_t.transform(Xt[tr]), scaler_t.transform(Xt[te])
        selector_t = RFE(RidgeClassifier(solver="lsqr"), n_features_to_select=k_t1,
                         step=0.5, importance_getter="auto")
        selector_t.fit(a, y[tr])
        selected_train.append(selector_t.transform(a))
        selected_test.append(selector_t.transform(b))
        selected_counts["t1"] = int(selector_t.support_.sum())
    ztr = np.concatenate(selected_train, axis=1)
    zte = np.concatenate(selected_test, axis=1)
    model = SVC(C=1.0, kernel="rbf", gamma="scale")
    model.fit(ztr, y[tr])
    return model.decision_function(zte), selected_counts


def metrics(y, score):
    pred = (score >= 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "auc": float(roc_auc_score(y, score)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fmri", default="outputs/data/cc200_fmri/dataset.npz")
    ap.add_argument("--t1", default="outputs/data/cc200_t1/dataset.npz")
    ap.add_argument("--out-dir", default="outputs/experiments/dong_replication")
    ap.add_argument("--modality", choices=["fmri", "t1", "fusion"], required=True)
    ap.add_argument("--split", choices=["site_stratified_5fold", "loso"], default="site_stratified_5fold")
    ap.add_argument("--k-fmri", type=int, default=4000)
    ap.add_argument("--k-t1", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    f = np.load(args.fmri, allow_pickle=True)
    t = np.load(args.t1, allow_pickle=True)
    ti = {int(sid): i for i, sid in enumerate(t["sub_id"])}
    pairs = [(i, ti[int(sid)]) for i, sid in enumerate(f["sub_id"]) if int(sid) in ti]
    if not pairs:
        ap.error("No shared participants between fMRI and T1 datasets")
    fi, tii = np.asarray(pairs).T
    for key in ("y", "site"):
        if not np.array_equal(f[key][fi].astype(str), t[key][tii].astype(str)):
            ap.error(f"fMRI/T1 {key} mismatch for matched subject IDs")

    # The source CC200 dataset stores Fisher-z values; Dong et al. describe
    # Pearson correlations, so invert Fisher-z before feature selection.
    Xf = np.tanh(f["X"][fi]).astype(np.float32)
    Xt = t["X"][tii].astype(np.float32)
    y, site = f["y"][fi].astype(int), f["site"][fi].astype(str)
    ids = f["sub_id"][fi]
    if args.modality in ("fmri", "fusion") and args.k_fmri > Xf.shape[1]:
        ap.error(f"k-fmri={args.k_fmri} exceeds available {Xf.shape[1]} features")
    if args.modality in ("t1", "fusion") and args.k_t1 > Xt.shape[1]:
        ap.error(f"k-t1={args.k_t1} exceeds available {Xt.shape[1]} features")

    splits = get_splits(site, y, args.split, args.seed)
    scores = np.full(len(y), np.nan)
    fold_rows = []
    for fold, (tr, te) in enumerate(splits, start=1):
        score, counts = fit_fold(Xf, Xt, y, tr, te, args.modality,
                                 args.k_fmri, args.k_t1)
        scores[te] = score
        fold_rows.append({"fold": fold, "n_train": int(len(tr)), "n_test": int(len(te)),
                          "held_out_sites": sorted(set(site[te])),
                          "selected_feature_counts": counts,
                          **metrics(y[te], score)})
        print(f"fold {fold}/{len(splits)}: n_test={len(te)} AUC={roc_auc_score(y[te], score):.3f}", flush=True)

    done = np.isfinite(scores)
    out = Path(args.out_dir) / args.split / args.modality
    out.mkdir(parents=True, exist_ok=True)
    from importlib import import_module
    c5 = import_module("classify_models")
    summary = {
        "paper": "Dong et al., Human Brain Mapping (2025)",
        "modality": args.modality,
        "split": args.split,
        "n": int(done.sum()),
        "n_asd": int(y[done].sum()),
        "n_td": int((y[done] == 0).sum()),
        "n_sites": int(len(set(site[done]))),
        "n_fmri_features_selected": args.k_fmri if args.modality in ("fmri", "fusion") else 0,
        "n_t1_features_selected": args.k_t1 if args.modality in ("t1", "fusion") else 0,
        "rfe_estimator": "RidgeClassifier; fitted within each training fold",
        "classifier": "RBF SVM, C=1, gamma=scale",
        "pooled": c5.summarize(y[done], scores[done]),
        "folds": fold_rows,
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame({"sub_id": ids[done], "site": site[done], "y": y[done],
                  "score": scores[done]}).to_csv(out / "predictions.csv", index=False)
    print(json.dumps(summary["pooled"], indent=2))
    print(f"Saved paper-replication outputs to {out}")


if __name__ == "__main__":
    main()
