"""Evaluate a late-fusion ensemble of the saved Linear and RBF SVMs.

This uses saved, site-grouped out-of-fold predictions and saved NYU predictions
from outputs/results/site_generalization. The 814 matched development IDs are
used for the validation summary; the two base classifiers were fitted by the
original run on the full 821-person non-NYU set. Blend weights are exploratory
and selected from non-NYU OOF predictions; the NYU figures are not used to
choose a weight.
"""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/results/site_generalization"
OUT = ROOT / "outputs/results/hybrid_score_fusion"
OUT.mkdir(parents=True, exist_ok=True)


def metrics(y, score, threshold=0.0):
    pred = np.asarray(score) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "auc": float(roc_auc_score(y, score)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def main():
    f = np.load(ROOT / "outputs/data/cc200_fmri/dataset.npz", allow_pickle=True)
    t = np.load(ROOT / "outputs/data/cc200_t1/dataset.npz", allow_pickle=True)
    matched = set(map(int, f["sub_id"])) & set(map(int, t["sub_id"]))
    dev_ids = {int(s) for s, site in zip(f["sub_id"], f["site"].astype(str))
               if site != "NYU"} & matched

    cv = pd.read_csv(SOURCE / "outer_validation_predictions.csv")
    cv = cv[cv.sub_id.isin(dev_ids)].copy()
    # Align same participant/fold scores and component thresholds.
    keys = ["fold", "sub_id", "site", "y_true"]
    wide = cv.pivot(index=keys, columns="model", values="score").reset_index()
    thresholds = cv.pivot(index=keys, columns="model", values="threshold").reset_index()
    wide = wide.rename(columns={"Linear SVM": "linear_score", "RBF SVM": "rbf_score"})
    thresholds = thresholds.rename(columns={"Linear SVM": "linear_threshold",
                                            "RBF SVM": "rbf_threshold"})
    wide = wide.merge(thresholds, on=keys, validate="one_to_one")
    # Center using each base model's development-selected decision threshold;
    # divide by OOF score SD so their different score scales are comparable.
    linear_sd = float(wide.linear_score.std(ddof=0))
    rbf_sd = float(wide.rbf_score.std(ddof=0))
    wide["linear_margin_z"] = (wide.linear_score - wide.linear_threshold) / max(linear_sd, 1e-9)
    wide["rbf_margin_z"] = (wide.rbf_score - wide.rbf_threshold) / max(rbf_sd, 1e-9)

    # Explore a small, fixed grid on development OOF scores only. These pooled
    # scores are used both to choose the blend and to describe it, so validation
    # performance is exploratory/optimistically biased; NYU remains the separate
    # within-run test set.
    weight_rows = []
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        score = w * wide.rbf_margin_z + (1 - w) * wide.linear_margin_z
        m = metrics(wide.y_true, score)
        weight_rows.append({"rbf_weight": w, "linear_weight": 1-w, **m})
    weight_df = pd.DataFrame(weight_rows)
    weight_df.to_csv(OUT / "development_oof_blend_weight_comparison.csv", index=False)
    # Select on development only, with balanced accuracy as the first criterion.
    chosen = weight_df.sort_values(["balanced_accuracy", "accuracy", "auc"],
                                   ascending=False).iloc[0]
    w = float(chosen.rbf_weight)
    wide["ensemble_score"] = w * wide.rbf_margin_z + (1 - w) * wide.linear_margin_z
    wide["ensemble_prediction"] = (wide.ensemble_score >= 0).astype(int)
    wide.to_csv(OUT / "development_oof_predictions.csv", index=False)
    cv_metrics = metrics(wide.y_true, wide.ensemble_score)

    test = pd.read_csv(SOURCE / "nyu_test_predictions.csv")
    test_score = test.pivot(index="sub_id", columns="model", values="score").reset_index()
    test_threshold = test.pivot(index="sub_id", columns="model", values="threshold").reset_index()
    test_labels = test.pivot(index="sub_id", columns="model", values="y_true").iloc[:, 0]
    test_wide = test_score.rename(columns={"Linear SVM": "linear_score", "RBF SVM": "rbf_score"})
    test_threshold = test_threshold.rename(columns={"Linear SVM": "linear_threshold",
                                                    "RBF SVM": "rbf_threshold"})
    test_wide = test_wide.merge(test_threshold, on="sub_id", validate="one_to_one")
    test_wide["y_true"] = test_labels.reindex(test_wide.sub_id).to_numpy()
    test_wide["linear_margin_z"] = (test_wide.linear_score - test_wide.linear_threshold) / max(linear_sd, 1e-9)
    test_wide["rbf_margin_z"] = (test_wide.rbf_score - test_wide.rbf_threshold) / max(rbf_sd, 1e-9)
    test_wide["ensemble_score"] = w * test_wide.rbf_margin_z + (1-w) * test_wide.linear_margin_z
    test_wide["y_pred"] = (test_wide.ensemble_score >= 0).astype(int)
    test_wide.to_csv(OUT / "nyu_test_predictions.csv", index=False)
    test_metrics = metrics(test_wide.y_true, test_wide.ensemble_score)

    rows = []
    for name, data, m in [
        ("Late fusion: Linear SVM + RBF SVM", wide, cv_metrics),
        ("Linear SVM base", wide, metrics(wide.y_true, wide.linear_margin_z)),
        ("RBF SVM base", wide, metrics(wide.y_true, wide.rbf_margin_z)),
    ]:
        rows.append({"model": name, "evaluation": "development OOF (exploratory)", **m})
    rows.append({"model": "Late fusion: Linear SVM + RBF SVM",
                 "evaluation": "NYU held-out test", **test_metrics})
    # Base test metrics use saved, development-selected thresholds from source.
    for model_name, model_key in [("Linear SVM base", "Linear SVM"),
                                  ("RBF SVM base", "RBF SVM")]:
        p = test[test.model == model_key]
        score = p.score.to_numpy() - p.threshold.to_numpy()
        rows.append({"model": model_name, "evaluation": "NYU held-out test",
                     **metrics(p.y_true, score)})
    pd.DataFrame(rows).to_csv(OUT / "summary_metrics.csv", index=False)

    cm = confusion_matrix(test_wide.y_true, test_wide.y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(cm, cmap="Blues")
    ax.set(title=f"Linear + RBF SVM score fusion on NYU ({test_metrics['accuracy']:.1%})",
           xticks=[0, 1], xticklabels=["TD", "ASD"],
           yticks=[0, 1], yticklabels=["TD", "ASD"],
           xlabel="Predicted", ylabel="True")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(int(v)), ha="center", va="center",
                color="white" if v > cm.max() * .55 else "black")
    fig.tight_layout(); fig.savefig(OUT / "nyu_confusion_matrix.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for name, y, score in [
        ("Late fusion", test_wide.y_true, test_wide.ensemble_score),
        ("Linear SVM", test[test.model == "Linear SVM"].y_true,
         test[test.model == "Linear SVM"].score - test[test.model == "Linear SVM"].threshold),
        ("RBF SVM", test[test.model == "RBF SVM"].y_true,
         test[test.model == "RBF SVM"].score - test[test.model == "RBF SVM"].threshold),
    ]:
        fpr, tpr, _ = roc_curve(y, score)
        ax.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={roc_auc_score(y, score):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="NYU ROC: SVM score fusion", xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=.2); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "nyu_roc_curves.png", dpi=180); plt.close(fig)

    protocol = {
        "hybrid": "late score fusion of Linear SVM and RBF SVM",
        "development_oof_n": int(len(wide)), "nyu_test_n": int(len(test_wide)),
        "development_ids": "814 matched non-NYU participants; source base models were fitted on 821 non-NYU participants",
        "component_source": str(SOURCE.relative_to(ROOT)),
        "margin": "(decision score - development-selected component threshold) / pooled development OOF score standard deviation",
        "selected_rbf_weight": w, "selected_linear_weight": 1-w,
        "selection": "small blend-weight grid selected on pooled development OOF balanced accuracy; this makes the reported development OOF blend performance exploratory and optimistic",
        "test_rule": "NYU labels were not used to select blend weights or component thresholds in this run; NYU has been used in previous project analyses, so it is not globally untouched",
        "limitation": "This reuses previously fitted base prediction files, not newly retrained models; it is a score-fusion experiment, not a new end-to-end checkpoint.",
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    (OUT / "README.md").write_text(f"""# Linear + RBF SVM score-fusion trial\n\nThis trial combines the decision margins of the saved Linear SVM and RBF SVM using standardized margins. The RBF weight selected from the development out-of-fold predictions was **{w:.2f}**; the linear weight was **{1-w:.2f}**.\n\nThe matched development OOF set contains 814 participants; NYU test contains 175. The saved component models in the source experiment were fitted on 821 non-NYU participants, so this trial is not exactly the same development cohort as the 814-person multimodal comparison. The OOF ensemble score was used to pick the blend weight, so its development score is exploratory and optimistic. NYU labels were not used to choose the blend weight in this run, though NYU has appeared in earlier project evaluations.\n\nSee `summary_metrics.csv`, `development_oof_blend_weight_comparison.csv`, `nyu_test_predictions.csv`, `nyu_confusion_matrix.png`, `nyu_roc_curves.png`, and `protocol.json`. This score-fusion trial uses existing saved component outputs; it does not create a standalone retrainable model checkpoint.\n""")
    print("Blend weight comparison:\n", weight_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Selected weights: RBF={w:.2f}, linear={1-w:.2f}")
    print("CV OOF metrics:", cv_metrics)
    print("NYU metrics:", test_metrics)


if __name__ == "__main__":
    main()
