"""Evaluate late fusion of independent fMRI and T1 RBF-SVM scores.

The cohort is the exact matched 989 participants (814 non-NYU, 175 NYU).
Each modality's scaler and univariate feature selector are fitted within each
site-grouped fold. A small blend-weight grid is selected on non-NYU OOF scores;
NYU is scored only after the blend rule is fixed.
"""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/results/hybrid_fmri_t1_late_fusion"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42


def metric(y, s):
    pred = np.asarray(s) >= 0
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "auc": float(roc_auc_score(y, s)),
            "sensitivity": float(tp / max(tp + fn, 1)),
            "specificity": float(tn / max(tn + fp, 1)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def fit_model(X, y, train_idx, k, C=1.0):
    k = min(int(k), X.shape[1])
    model = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k),
                          SVC(C=C, kernel="rbf", gamma="scale"))
    model.fit(X[train_idx], y[train_idx])
    return model


def main():
    f = np.load(ROOT / "outputs/data/cc200_fmri/dataset.npz", allow_pickle=True)
    t = np.load(ROOT / "outputs/data/cc200_t1/dataset.npz", allow_pickle=True)
    ti = {int(s): i for i, s in enumerate(t["sub_id"])}
    pairs = [(i, ti[int(s)]) for i, s in enumerate(f["sub_id"]) if int(s) in ti]
    fi, tj = np.asarray(pairs).T
    for key in ("y", "site"):
        if not np.array_equal(f[key][fi].astype(str), t[key][tj].astype(str)):
            raise ValueError(f"Matched {key} labels/sites disagree")
    Xf = np.tanh(f["X"][fi]).astype(np.float32)
    Xt = t["X"][tj].astype(np.float32)
    y, site, ids = f["y"][fi].astype(int), f["site"][fi].astype(str), f["sub_id"][fi].astype(int)
    dev = np.flatnonzero(site != "NYU")
    nyu = np.flatnonzero(site == "NYU")
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    splits = list(outer.split(np.zeros(len(dev)), y[dev], groups=site[dev]))
    oof_f = np.full(len(y), np.nan); oof_t = np.full(len(y), np.nan)
    foldrows = []
    for fold, (trloc, valoc) in enumerate(splits, 1):
        tr, va = dev[trloc], dev[valoc]
        fm = fit_model(Xf, y, tr, k=4000, C=1.0)
        tm = fit_model(Xt, y, tr, k=400, C=1.0)
        oof_f[va] = fm.decision_function(Xf[va])
        oof_t[va] = tm.decision_function(Xt[va])
        foldrows.append({"fold": fold, "n_train": len(tr), "n_validation": len(va),
                         "training_sites": ";".join(sorted(set(site[tr]))),
                         "validation_sites": ";".join(sorted(set(site[va])))})
        print(f"fold {fold}/5 complete; train={len(tr)}, validation={len(va)}", flush=True)

    # Normalize component decision scales using only development OOF outputs.
    sf = float(np.nanstd(oof_f[dev])); st = float(np.nanstd(oof_t[dev]))
    zf = oof_f / max(sf, 1e-9); zt = oof_t / max(st, 1e-9)
    grid = []
    for w in np.linspace(0, 1, 11):
        score = w * zf[dev] + (1 - w) * zt[dev]
        m = metric(y[dev], score)
        grid.append({"fmri_weight": float(w), "t1_weight": float(1-w), **m})
    grid_df = pd.DataFrame(grid)
    # Weight is selected on development OOF only. OOF score is exploratory
    # because the same OOF predictions are used to choose and report the weight.
    chosen = grid_df.sort_values(["balanced_accuracy", "accuracy", "auc"],
                                 ascending=False).iloc[0]
    w = float(chosen.fmri_weight)
    cv_score = w * zf[dev] + (1 - w) * zt[dev]

    fm = fit_model(Xf, y, dev, k=4000, C=1.0)
    tm = fit_model(Xt, y, dev, k=400, C=1.0)
    test_f = fm.decision_function(Xf[nyu]) / max(sf, 1e-9)
    test_t = tm.decision_function(Xt[nyu]) / max(st, 1e-9)
    test_score = w * test_f + (1-w) * test_t
    model_dir = ROOT / "models/hybrid_fmri_t1_late_fusion"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"fmri_model": fm, "t1_model": tm,
                 "fmri_weight": w, "t1_weight": 1-w,
                 "fmri_oof_score_sd": sf, "t1_oof_score_sd": st,
                 "threshold": 0.0,
                 "class_order": ["TD", "ASD"]},
                model_dir / "late_fusion_svm.joblib", compress=3)

    metrics_rows = []
    metrics_rows.append({"model": "Late fusion fMRI + T1 RBF-SVM", "evaluation": "development OOF (exploratory)", **metric(y[dev], cv_score)})
    metrics_rows.append({"model": "fMRI RBF-SVM base", "evaluation": "development OOF", **metric(y[dev], zf[dev])})
    metrics_rows.append({"model": "T1 RBF-SVM base", "evaluation": "development OOF", **metric(y[dev], zt[dev])})
    metrics_rows.append({"model": "Late fusion fMRI + T1 RBF-SVM", "evaluation": "NYU held-out test", **metric(y[nyu], test_score)})
    metrics_rows.append({"model": "fMRI RBF-SVM base", "evaluation": "NYU held-out test", **metric(y[nyu], test_f)})
    metrics_rows.append({"model": "T1 RBF-SVM base", "evaluation": "NYU held-out test", **metric(y[nyu], test_t)})
    summary = pd.DataFrame(metrics_rows)
    summary.to_csv(OUT / "summary_metrics.csv", index=False)
    grid_df.to_csv(OUT / "development_oof_weight_comparison.csv", index=False)
    pd.DataFrame(foldrows).to_csv(OUT / "folds.csv", index=False)
    pred = pd.DataFrame({"sub_id": ids[nyu], "site": site[nyu], "y_true": y[nyu],
                         "fmri_score": test_f, "t1_score": test_t,
                         "ensemble_score": test_score,
                         "y_pred": (test_score >= 0).astype(int)})
    pred.to_csv(OUT / "nyu_predictions.csv", index=False)
    pd.DataFrame({"sub_id": ids[dev], "site": site[dev], "y_true": y[dev],
                  "fmri_oof_score": zf[dev], "t1_oof_score": zt[dev],
                  "ensemble_oof_score": cv_score,
                  "y_pred": (cv_score >= 0).astype(int)}).to_csv(OUT / "development_oof_predictions.csv", index=False)

    # Graphs
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(grid_df.fmri_weight, grid_df.accuracy * 100, marker="o", label="Accuracy")
    ax.plot(grid_df.fmri_weight, grid_df.balanced_accuracy * 100, marker="s", label="Balanced accuracy")
    ax.axvline(w, color="gray", linestyle="--", label=f"Selected fMRI weight={w:.2f}")
    ax.set(xlabel="fMRI score weight (remaining weight is T1)", ylabel="Development OOF (%)",
           title="Choose fMRI/T1 late-fusion weight on development data")
    ax.grid(alpha=.2); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(OUT / "development_weight_selection.png", dpi=180); plt.close(fig)
    cm = confusion_matrix(y[nyu], test_score >= 0, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.2, 4.5)); ax.imshow(cm, cmap="Blues")
    ax.set(title=f"fMRI + T1 late fusion on NYU ({accuracy_score(y[nyu], test_score >= 0):.1%})",
           xticks=[0, 1], xticklabels=["TD", "ASD"], yticks=[0, 1], yticklabels=["TD", "ASD"],
           xlabel="Predicted", ylabel="True")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(int(v)), ha="center", va="center", color="white" if v > cm.max()*.55 else "black")
    fig.tight_layout(); fig.savefig(OUT / "nyu_confusion_matrix.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for name, score in [("Late fusion", test_score), ("fMRI", test_f), ("T1", test_t)]:
        fpr, tpr, _ = roc_curve(y[nyu], score)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y[nyu], score):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="NYU ROC: modality score fusion", xlim=(0,1), ylim=(0,1.02))
    ax.grid(alpha=.2); ax.legend(loc="lower right", fontsize=8); fig.tight_layout()
    fig.savefig(OUT / "nyu_roc_curves.png", dpi=180); plt.close(fig)

    protocol = {
        "cohort": {"total": int(len(y)), "development_non_nyu": int(len(dev)), "nyu_test": int(len(nyu))},
        "outer_validation": "5-fold StratifiedGroupKFold by site; all preprocessing fit within each fold",
        "base_models": {"fMRI": "StandardScaler + SelectKBest(f_classif, 4000) + RBF-SVM(C=1)",
                        "T1": "StandardScaler + SelectKBest(f_classif, 400) + RBF-SVM(C=1)"},
        "fusion": "weighted average of modality decision scores divided by each modality's OOF score SD; threshold zero",
        "weight_selection": "development OOF balanced accuracy across fMRI weight grid 0.0 to 1.0",
        "caveat": "The same pooled OOF scores are used to choose and report the blend weight, so development metrics are optimistic. NYU is used only for final scoring in this run, but has appeared in prior project analyses.",
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    (OUT / "README.md").write_text(f"""# fMRI + T1 late-fusion trial\n\nIndependent fMRI and T1 RBF-SVMs were trained on the matched cohort (814 non-NYU development participants, 175 NYU test participants). Their decision scores were standardized by their development out-of-fold spread and combined. The selected fMRI/T1 weights were **{w:.2f}/{1-w:.2f}**.\n\nThe component pipelines and model settings are in `protocol.json`; fold scores, candidate weights, NYU metrics, predictions and plots are saved here. The blend weight was selected on pooled development OOF scores, so the development OOF score is optimistic. NYU was not used to select the weight in this run, though NYU has been used in previous project work.\n""")
    print("Selected weights fMRI/T1:", w, 1-w)
    print("Weight grid:\n", grid_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("Metrics:\n", summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
