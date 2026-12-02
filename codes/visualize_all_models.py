"""Make mentor-ready evaluation plots from saved NYU predictions and CV folds.

Run from any directory with the project Python environment:
    python codes/visualize_all_models.py

Each experiment is kept in its own folder because the model settings differ.
The script never invents ROC data: models without per-subject decision scores
get an explicit note that an ROC curve cannot be reconstructed from AUC alone.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "outputs/results/all_models_visualization"


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def scores_for(pred: pd.DataFrame) -> dict:
    y = pred["y_true"].astype(int).to_numpy()
    yp = pred["y_pred"].astype(int).to_numpy()
    s = pred["score"].astype(float).to_numpy()
    cm = confusion_matrix(y, yp, labels=[0, 1])
    pr, rc, f1, support = precision_recall_fscore_support(
        y, yp, labels=[0, 1], zero_division=0
    )
    return {
        "n_test": int(len(y)),
        "accuracy": float(accuracy_score(y, yp)),
        "balanced_accuracy": float(balanced_accuracy_score(y, yp)),
        "auc": float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan,
        "td_precision": float(pr[0]), "td_recall": float(rc[0]), "td_f1": float(f1[0]),
        "asd_precision": float(pr[1]), "asd_recall_sensitivity": float(rc[1]),
        "asd_f1": float(f1[1]), "specificity": float(rc[0]),
        "td_support": int(support[0]), "asd_support": int(support[1]),
        "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        "confusion_matrix": cm,
    }


def plot_confusion(cm: np.ndarray, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=[0, 1], xticklabels=["Predicted TD", "Predicted ASD"],
           yticks=[0, 1], yticklabels=["True TD", "True ASD"], title=title)
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(int(value)), ha="center", va="center", fontsize=14,
                color="white" if value > cm.max() * .55 else "black")
    fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_roc(items: list[dict], path: Path, title: str) -> list[str]:
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    missing = []
    for item in items:
        pred = item.get("pred")
        if pred is None or "score" not in pred or pred["score"].nunique() < 2:
            missing.append(item["name"])
            continue
        y = pred["y_true"].astype(int).to_numpy()
        score = pred["score"].astype(float).to_numpy()
        if len(np.unique(y)) < 2:
            missing.append(item["name"])
            continue
        fpr, tpr, _ = roc_curve(y, score)
        auc = roc_auc_score(y, score)
        ax.plot(fpr, tpr, lw=1.8, label=f"{item['name']} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title=title, xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=.22)
    if any(item.get("pred") is not None for item in items):
        ax.legend(loc="lower right", fontsize=7, framealpha=.9)
    else:
        ax.text(.5, .48, "Per-participant prediction scores were not saved;\nROC curves cannot be reconstructed from AUC values alone.",
                ha="center", va="center", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return missing


def make_accuracy_plot(items: list[dict], path: Path, title: str) -> None:
    labels = [i["name"] for i in items]
    x = np.arange(len(items))
    w = .25
    fig, ax = plt.subplots(figsize=(max(9, len(items) * 1.15), 6.1))
    for shift, key, label, color in [
        (-w, "cv_train", "CV fold training mean", "#4c78a8"),
        (0, "cv_val", "Site validation mean", "#f28e2b"),
        (w, "test_acc", "NYU test", "#59a14f"),
    ]:
        vals = [i.get(key, np.nan) * 100 for i in items]
        ax.bar(x + shift, vals, w, label=label, color=color)
        for xx, yy in zip(x + shift, vals):
            if np.isfinite(yy):
                ax.text(xx, yy + 1.1, f"{yy:.1f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set(xticks=x, xticklabels=labels, ylabel="Accuracy (%)", ylim=(0, 112), title=title)
    ax.tick_params(axis="x", labelrotation=35, labelsize=8)
    ax.grid(axis="y", alpha=.22)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def add_group(group: str, description: str, pred_path: Path, fold_path: Path,
              test_metrics_path: Path | None = None, fold_model_map: dict | None = None,
              fold_columns: tuple[str, str] = ("training_accuracy", "validation_accuracy"),
              aggregate_path: Path | None = None,
              extra_models: list[dict] | None = None,
              extra_fold_path: Path | None = None,
              extra_test_metrics_path: Path | None = None,
              model_names_override: list[str] | None = None) -> list[dict]:
    target = OUT_ROOT / group
    target.mkdir(parents=True, exist_ok=True)
    preds = read_csv(pred_path)
    folds = read_csv(fold_path)
    if extra_fold_path:
        more_folds = read_csv(extra_fold_path)
        if not more_folds.empty:
            folds = pd.concat([folds, more_folds], ignore_index=True)
    test_metrics = read_csv(test_metrics_path) if test_metrics_path else pd.DataFrame()
    if extra_test_metrics_path:
        more_metrics = read_csv(extra_test_metrics_path)
        if not more_metrics.empty:
            test_metrics = pd.concat([test_metrics, more_metrics], ignore_index=True)
    aggregates = read_csv(aggregate_path) if aggregate_path else pd.DataFrame()
    model_names = list(preds["model"].dropna().unique()) if not preds.empty and "model" in preds else list(model_names_override or [])
    if extra_models:
        model_names.extend(x["name"] for x in extra_models if x["name"] not in model_names)
    map_f = fold_model_map or {}
    items = []
    for name in model_names:
        pred = preds[preds.model == name].copy() if not preds.empty and "model" in preds else (preds.copy() if not preds.empty and model_names_override else None)
        if pred is not None and pred.empty:
            pred = None
        f_name = map_f.get(name, name)
        fg = folds[folds.model == f_name].copy() if not folds.empty and "model" in folds else pd.DataFrame()
        if fg.empty and group == "site_weighting" and not folds.empty:
            fg = folds.copy()
        if not fg.empty:
            train_col, val_col = fold_columns
            cv_train = float(fg[train_col].mean()) if train_col in fg else np.nan
            cv_val = float(fg[val_col].mean()) if val_col in fg else np.nan
            cv_val_sd = float(fg[val_col].std(ddof=1)) if val_col in fg and len(fg) > 1 else np.nan
        else:
            cv_train = cv_val = cv_val_sd = np.nan
        row = test_metrics[test_metrics.model == name].iloc[0].to_dict() if not test_metrics.empty and "model" in test_metrics and (test_metrics.model == name).any() else {}
        if pred is not None:
            met = scores_for(pred)
        else:
            met = {}
        # If no participant predictions were stored, use exact saved confusion
        # counts and summary AUC when available; never synthesize scores.
        def first(*keys):
            for key in keys:
                if key in row and pd.notna(row[key]):
                    return row[key]
            return np.nan
        if not met and row:
            tn, fp, fn, tp = [first(k) for k in ("tn", "fp", "fn", "tp")]
            if all(pd.notna(v) for v in (tn, fp, fn, tp)):
                cm = np.array([[int(tn), int(fp)], [int(fn), int(tp)]])
                n = int(cm.sum())
                td_precision = float(tn / max(tn + fn, 1))
                td_recall = float(tn / max(tn + fp, 1))
                asd_precision = float(tp / max(tp + fp, 1))
                asd_recall = float(tp / max(tp + fn, 1))
                met = {"n_test": n, "accuracy": float((tn + tp) / n),
                       "balanced_accuracy": float((tn / max(tn + fp, 1) + tp / max(tp + fn, 1)) / 2),
                       "auc": float(first("auc", "nyu_test_auc")),
                       "td_precision": td_precision, "td_recall": td_recall,
                       "td_f1": float(2 * td_precision * td_recall / max(td_precision + td_recall, 1e-12)),
                       "asd_precision": asd_precision,
                       "asd_recall_sensitivity": asd_recall,
                       "asd_f1": float(2 * asd_precision * asd_recall / max(asd_precision + asd_recall, 1e-12)),
                       "specificity": float(tn / max(tn + fp, 1)), "tn": int(tn), "fp": int(fp),
                       "fn": int(fn), "tp": int(tp), "confusion_matrix": cm}
        item = {"name": name, "pred": pred, "cv_train": cv_train, "cv_val": cv_val,
                "cv_val_sd": cv_val_sd, "test_acc": met.get("accuracy", float(first("accuracy", "nyu_test_accuracy"))),
                "metrics": met, "test_auc": met.get("auc", float(first("auc", "nyu_test_auc"))),
                "roc_missing": pred is None}
        items.append(item)
        mdir = target / "per_model" / slug(name)
        mdir.mkdir(parents=True, exist_ok=True)
        cm = met.get("confusion_matrix")
        if cm is None and all(k in met for k in ("tn", "fp", "fn", "tp")):
            cm = np.array([[met["tn"], met["fp"]], [met["fn"], met["tp"]]])
        if cm is not None:
            plot_confusion(cm, f"{name}: NYU held-out test", mdir / "confusion_matrix.png")
        if pred is not None:
            plot_roc([item], mdir / "roc_curve.png", f"ROC: {name} on NYU test")
        else:
            # AUC alone gives no unique ROC coordinates, so make that limitation visible.
            plot_roc([item], mdir / "roc_curve_unavailable.png", f"ROC unavailable: {name}")
        serial = {k: v for k, v in met.items() if k != "confusion_matrix"}
        serial.update({"model": name, "cv_training_accuracy_mean": cv_train,
                       "cv_validation_accuracy_mean": cv_val, "cv_validation_accuracy_sd": cv_val_sd,
                       "test_source": "saved individual NYU predictions" if pred is not None else "saved aggregate metrics only"})
        pd.DataFrame([serial]).to_json(mdir / "classification_report.json", orient="records", indent=2)

    if not items:
        return []
    make_accuracy_plot(items, target / "train_validation_test_accuracy.png", description + ": train / validation / NYU test")
    missing = plot_roc(items, target / "nyu_roc_curves.png", description + ": NYU ROC curves")
    # Combined confusion matrix sheet, plus the individually legible panels.
    ncols = 3
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.1, nrows * 3.7), squeeze=False)
    for ax, item in zip(axes.flat, items):
        cm = item["metrics"].get("confusion_matrix")
        if cm is None and all(k in item["metrics"] for k in ("tn", "fp", "fn", "tp")):
            m = item["metrics"]; cm = np.array([[m['tn'], m['fp']], [m['fn'], m['tp']]])
        if cm is None:
            ax.axis("off"); continue
        ax.imshow(cm, cmap="Blues")
        ax.set(title=item["name"], xticks=[0, 1], xticklabels=["TD", "ASD"], yticks=[0, 1], yticklabels=["TD", "ASD"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, str(int(value)), ha="center", va="center", fontsize=10,
                    color="white" if value > cm.max() * .55 else "black")
    for ax in list(axes.flat)[len(items):]: ax.axis("off")
    fig.suptitle(description + ": NYU test confusion matrices", y=1.01)
    fig.tight_layout(); fig.savefig(target / "confusion_matrices_all_models.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    records = []
    for item in items:
        rec = {k: v for k, v in item["metrics"].items() if k != "confusion_matrix"}
        rec.update({"experiment_group": group, "model": item["name"],
                    "cv_training_accuracy_mean": item["cv_train"],
                    "cv_validation_accuracy_mean": item["cv_val"],
                    "cv_validation_accuracy_sd": item["cv_val_sd"],
                    "test_auc": item["test_auc"], "roc_curve_available": not item["roc_missing"]})
        records.append(rec)
    pd.DataFrame(records).to_csv(target / "classification_reports.csv", index=False)
    (target / "README.md").write_text(
        f"# {description}\n\n{len(items)} model variants have saved evaluation results in this experiment group. "
        "Accuracy plot, ROC curves, confusion-matrix sheet, and per-model figures/reports are included. "
        + (f"ROC scores were unavailable for: {', '.join(missing)}. Their saved aggregate AUC values are reported in the CSV, but a ROC curve cannot be reconstructed without participant-level decision scores.\n" if missing else "All listed models have participant-level NYU scores for ROC plotting.\n")
    )
    return records


def make_nine_model_comparison() -> None:
    """One matched 814/175 comparison: the seven saved baseline models + two temporal models."""
    target = OUT_ROOT / "08_main_comparison_nine_models"
    target.mkdir(parents=True, exist_ok=True)
    stale_per_model = target / "per_model"
    if stale_per_model.exists():
        shutil.rmtree(stale_per_model)
    primary_names = {
        "svm_t1": "SVM | T1 features",
        "svm_fusion": "SVM | fMRI + T1",
        "gcn_fmri": "GCN | fMRI connectivity",
        "gcn_t1": "GCN | T1 features",
        "gcn_fusion": "GCN | fMRI + T1",
        "stgcn_fmri": "ST-GCN | fMRI",
    }
    ts_names = {"1D-CNN": "1D-CNN | ROI time series", "GC-GRU": "GC-GRU | ROI time series"}
    primary_pred = read_csv(ROOT / "outputs/results/primary_nyu_holdout/nyu_final_test_predictions.csv")
    ts_pred = read_csv(ROOT / "outputs/results/timeseries_deep_models/nyu_test_predictions.csv")
    primary_fold = read_csv(ROOT / "outputs/results/primary_nyu_holdout/fold_metrics.csv")
    primary_test = read_csv(ROOT / "outputs/results/primary_nyu_holdout/nyu_final_test_metrics.csv")
    ts_fold = read_csv(ROOT / "outputs/results/timeseries_deep_models/outer_fold_metrics.csv")
    ts_test = read_csv(ROOT / "outputs/results/timeseries_deep_models/nyu_test_metrics.csv")
    reg_pred = read_csv(ROOT / "outputs/results/regularization/nyu_test_predictions.csv")
    reg_fold = read_csv(ROOT / "outputs/results/regularization/outer_fold_metrics.csv")
    primary_pred = primary_pred[primary_pred.model != "svm_fmri"].copy()
    primary_fold = primary_fold[primary_fold.model != "svm_fmri"].copy()
    reg_pred = reg_pred[reg_pred.model == "RFE-RBF-SVM fMRI"].copy()
    reg_fold = reg_fold[reg_fold.model == "RFE-RBF-SVM fMRI"].copy()
    reg_pred["display_name"] = "Selected RFE-RBF-SVM | fMRI"
    reg_fold["display_name"] = "Selected RFE-RBF-SVM | fMRI"
    primary_pred["display_name"] = primary_pred.model.map(primary_names)
    ts_pred["display_name"] = ts_pred.model.map(ts_names)
    primary_fold["display_name"] = primary_fold.model.map(primary_names)
    ts_fold["display_name"] = ts_fold.model.map(ts_names)
    pred = pd.concat([reg_pred, primary_pred, ts_pred], ignore_index=True)
    fold = pd.concat([reg_fold, primary_fold, ts_fold], ignore_index=True)
    items=[]; reports=[]
    ordered=["Selected RFE-RBF-SVM | fMRI"]+list(primary_names.values())+list(ts_names.values())
    representations={
        "Selected RFE-RBF-SVM | fMRI":"CC200 fMRI functional-connectivity edges",
        "SVM | T1 features":"T1-derived structural features",
        "SVM | fMRI + T1":"fMRI connectivity + T1 structural features",
        "GCN | fMRI connectivity":"fMRI connectivity features",
        "GCN | T1 features":"T1-derived structural features",
        "GCN | fMRI + T1":"fMRI connectivity + T1 structural features",
        "ST-GCN | fMRI":"fMRI temporal/graph input",
        "1D-CNN | ROI time series":"CC200 ROI time series",
        "GC-GRU | ROI time series":"CC200 ROI time series + ROI graph",
    }
    for name in ordered:
        p=pred[pred.display_name==name].copy()
        f=fold[fold.display_name==name]
        train_col = "training_accuracy" if "training_accuracy" in f and f.training_accuracy.notna().any() else "train_accuracy"
        train=f[train_col].mean(); val=f.validation_accuracy.mean(); sd=f.validation_accuracy.std(ddof=1)
        met=scores_for(p)
        item={"name":name,"pred":p,"cv_train":float(train),"cv_val":float(val),"cv_val_sd":float(sd),"test_acc":met["accuracy"],"metrics":met,"test_auc":met["auc"],"roc_missing":False}
        items.append(item)
        serial={k:v for k,v in met.items() if k!="confusion_matrix"}
        serial.update({"model":name,"cv_training_accuracy_mean":train,"cv_validation_accuracy_mean":val,"cv_validation_accuracy_sd":sd,
                       "evaluation":"same site-grouped folds on 814 non-NYU participants and same 175-person NYU holdout",
                       "input_representation":representations[name]})
        if name == "Selected RFE-RBF-SVM | fMRI":
            final_train = pd.read_json(ROOT / "outputs/results/regularization/final_model_training_metrics.json", typ="series")
            serial["final_refit_training_accuracy"] = float(final_train["accuracy"])
        elif name in ts_names.values():
            old_name = next(k for k,v in ts_names.items() if v==name)
            serial["final_refit_training_accuracy"] = float(ts_test.loc[ts_test.model==old_name,"final_train_accuracy"].iloc[0])
        else:
            old_name = next(k for k,v in primary_names.items() if v==name)
            serial["final_refit_training_accuracy"] = float(primary_test.loc[primary_test.model==old_name,"final_train_accuracy"].iloc[0])
        reports.append(serial)
        mdir=target/"per_model"/slug(name); mdir.mkdir(parents=True,exist_ok=True)
        plot_confusion(met["confusion_matrix"],f"{name}: NYU holdout",mdir/"confusion_matrix.png")
        plot_roc([item],mdir/"roc_curve.png",f"ROC: {name} on NYU holdout")
    description="Nine model configurations: selected RFE-RBF-SVM + 6 SVM/GCN/ST-GCN baselines + 1D-CNN + GC-GRU"
    make_accuracy_plot(items,target/"train_validation_test_accuracy.png",description)
    plot_roc(items,target/"nyu_roc_curves.png",description+": NYU test ROC")
    ncols=3; nrows=int(np.ceil(len(items)/ncols)); fig,axes=plt.subplots(nrows,ncols,figsize=(ncols*4.2,nrows*3.8),squeeze=False)
    for ax,item in zip(axes.flat,items):
        cm=item["metrics"]["confusion_matrix"]; ax.imshow(cm,cmap="Blues")
        ax.set(title=item["name"],xticks=[0,1],xticklabels=["TD","ASD"],yticks=[0,1],yticklabels=["TD","ASD"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(int(v)),ha="center",va="center",fontsize=10,color="white" if v>cm.max()*.55 else "black")
    fig.suptitle(description+": NYU confusion matrices",y=1.01); fig.tight_layout(); fig.savefig(target/"confusion_matrices_all_nine.png",dpi=170,bbox_inches="tight"); plt.close(fig)
    pd.DataFrame(reports).to_csv(target/"classification_reports.csv",index=False)
    (target/"README.md").write_text(
        "# Main nine-model comparison\n\n"
        "The selected regularized fMRI RFE-RBF-SVM, six other baseline configurations (two SVM, three GCN, one ST-GCN), plus 1D-CNN and GC-GRU. "
        "All use 814 non-NYU participants for five-fold site-grouped development and the same 175-person NYU holdout. "
        "The input types differ: SVM/GCN/ST-GCN runs use their saved connectivity or T1 feature inputs; the 1D-CNN and GC-GRU use CC200 ROI time-series. "
        "Read this as a comparison of project model configurations, with different input representations, not as an isolated architecture-only study.\n\n"
        "Figures: `train_validation_test_accuracy.png`, `nyu_roc_curves.png`, and `confusion_matrices_all_nine.png`. "
        "Per-model confusion/ROC figures are in `per_model/`; classification statistics are in `classification_reports.csv`.\n\n"
        "The selected model's 100% final refit training score is in `classification_reports.csv`; this is an in-sample score. Its mean site-grouped CV validation is 59.2%, and NYU accuracy is 76.6%.\n"
    )


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_records = []
    all_records += add_group(
        "01_primary_nyu_holdout", "Primary held-out NYU comparison (814 development / 175 test)",
        ROOT / "outputs/results/primary_nyu_holdout/nyu_final_test_predictions.csv",
        ROOT / "outputs/results/primary_nyu_holdout/fold_metrics.csv",
        ROOT / "outputs/results/primary_nyu_holdout/nyu_final_test_metrics.csv",
        fold_columns=("train_accuracy", "validation_accuracy"),
        aggregate_path=ROOT / "outputs/results/primary_nyu_holdout/model_summary.csv")
    all_records += add_group(
        "02_model_tuning", "Tuned classic ML models and tuned population GCNs",
        ROOT / "outputs/results/model_tuning/nyu_test_predictions.csv",
        ROOT / "outputs/results/model_tuning/outer_fold_metrics.csv",
        ROOT / "outputs/results/model_tuning/nyu_test_metrics.csv",
        fold_columns=("training_accuracy", "validation_accuracy"),
        aggregate_path=ROOT / "outputs/results/model_tuning/tuned_model_summary.csv",
        extra_models=[{"name": n} for n in ["Tuned Population GCN fmri", "Tuned Population GCN fusion"]],
        extra_fold_path=ROOT / "outputs/results/model_tuning/gcn_outer_fold_metrics.csv",
        extra_test_metrics_path=ROOT / "outputs/results/model_tuning/gcn_nyu_test_metrics.csv")
    all_records += add_group(
        "03_regularization", "Stronger regularization comparison",
        ROOT / "outputs/results/regularization/nyu_test_predictions.csv",
        ROOT / "outputs/results/regularization/outer_fold_metrics.csv",
        ROOT / "outputs/results/regularization/nyu_test_metrics.csv",
        fold_columns=("training_accuracy", "validation_accuracy"),
        aggregate_path=ROOT / "outputs/results/regularization/model_summary.csv")
    all_records += add_group(
        "04_compact_models", "Compact low-overfit models (separate model-selection run)",
        ROOT / "outputs/results/overfit_reduction/compact_models_nyu_predictions.csv",
        ROOT / "outputs/results/overfit_reduction/fold_metrics.csv",
        ROOT / "outputs/results/overfit_reduction/compact_models_nyu_test.csv",
        fold_model_map={"Compact fMRI RBF-SVM": "fMRI RBF-SVM",
                        "Compact fMRI+T1 Population GCN": "Population GCN fMRI+T1"},
        fold_columns=("train_accuracy", "validation_accuracy"),
        aggregate_path=ROOT / "outputs/results/overfit_reduction/model_summary.csv")
    all_records += add_group(
        "05_site_generalization", "Threshold-tuned site-generalization SVM comparison",
        ROOT / "outputs/results/site_generalization/nyu_test_predictions.csv",
        ROOT / "outputs/results/site_generalization/outer_fold_metrics.csv",
        ROOT / "outputs/results/site_generalization/nyu_test_metrics.csv",
        fold_columns=("training_accuracy", "validation_accuracy"),
        aggregate_path=ROOT / "outputs/results/site_generalization/model_summary.csv")
    all_records += add_group(
        "06_site_weighting", "Site-weighted linear SVM",
        ROOT / "outputs/results/site_weighting/nyu_test_predictions.csv",
        ROOT / "outputs/results/site_weighting/outer_fold_metrics.csv",
        ROOT / "outputs/results/site_weighting/nyu_test_metrics.csv",
        fold_columns=("training_accuracy", "validation_accuracy"),
        aggregate_path=ROOT / "outputs/results/site_weighting/model_summary.csv",
        model_names_override=["Site-weighted Linear SVM"])
    all_records += add_group(
        "07_timeseries_deep_models", "Raw ROI time-series 1D-CNN and GC-GRU comparison",
        ROOT / "outputs/results/timeseries_deep_models/nyu_test_predictions.csv",
        ROOT / "outputs/results/timeseries_deep_models/outer_fold_metrics.csv",
        ROOT / "outputs/results/timeseries_deep_models/nyu_test_metrics.csv",
        fold_columns=("training_accuracy", "validation_accuracy"),
        aggregate_path=ROOT / "outputs/results/timeseries_deep_models/model_summary.csv")
    make_nine_model_comparison()
    pd.DataFrame(all_records).to_csv(OUT_ROOT / "all_saved_model_classification_reports.csv", index=False)
    # Final current selection has a separately calculated in-sample score.
    selected = pd.read_json(ROOT / "outputs/results/regularization/final_model_training_metrics.json", typ="series")
    (OUT_ROOT / "README.md").write_text(
        "# Mentor evaluation visualizations\n\n"
        "This folder contains matching evaluation graphics for every saved model experiment with usable results. "
        "Each experiment has separate train/validation/NYU test accuracy, NYU ROC curves where participant-level scores exist, "
        "confusion matrices, and classification reports. Different experiments are separated because they used different tuning settings.\n\n"
        "## Experiment folders\n\n"
        "- `01_primary_nyu_holdout/`: 7 baseline SVM, GCN, and ST-GCN variants evaluated with the same NYU holdout.\n"
        "- `02_model_tuning/`: tuned classical ML variants and tuned GCN variants. The tuned GCN participant-level scores were not saved, so their aggregate metrics/confusion counts are shown but their ROC curves cannot be reconstructed.\n"
        "- `03_regularization/`: three stronger-regularization candidates.\n"
        "- `04_compact_models/`: two compact candidates.\n"
        "- `05_site_generalization/` and `06_site_weighting/`: separate threshold/site-weighting experiments.\n"
        "- `07_timeseries_deep_models/`: 1D-CNN and GC-GRU trained directly from CC200 ROI time-series.\n\n"
        "- `08_main_comparison_nine_models/`: selected SVM plus eight alternatives with combined mentor figures and reports.\n"
        "- `../timeseries_deep_models/signal_visualization/`: three ROI signal traces and the heatmap for all 200 ROIs in one sample.\n\n"
        "The final selected RFE-RBF-SVM has a 100% resubstitution training score on the 814 participants used to fit it, "
        "59.2% mean site-grouped validation accuracy, and 76.6% NYU holdout accuracy. The 100% is an in-sample result and signals overfitting; it is separate from the 90.6% mean training score across CV folds.\n\n"
        "For the tuned population GCN variants in `02_model_tuning`, participant-level test scores were not saved; their ROC curves cannot be reconstructed from aggregate AUC alone.\n\n"
        "`all_saved_model_classification_reports.csv` combines metrics for models with saved result artifacts. For the selected SVM's separate full-refit training metrics, see `../regularization/final_model_training_metrics.json`.\n"
    )
    print(f"Wrote visualization package to {OUT_ROOT}")
    print(f"Models with saved evaluation artifacts: {len(all_records)}")


if __name__ == "__main__":
    main()
