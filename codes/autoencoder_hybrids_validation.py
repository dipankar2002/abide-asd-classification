"""Evaluate autoencoder + RBF-SVM / population-GCN hybrids.

NYU is held out for the final test. Validation is performed on non-NYU
participants with three alternatives: site-grouped five-fold CV, leave-one-
site-out CV, and a stratified participant-level 80:20 split (random split is
included as an easier comparison and may share sites across train/validation).

The autoencoder sees only each split's training participants. To keep the
high-dimensional CC200 input tractable, the top 2,000 highest-variance edges
are selected using training data only, standardized, and encoded to 64 latent
features. The same latent representation is given to both classifiers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
                                     train_test_split)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/results/autoencoder_hybrids"
MODEL_DIR = ROOT / "models/autoencoder_hybrids"
OUT.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "codes"))
from population_gcn import PopulationGCN, make_graph  # noqa: E402

SEED = 42
N_EDGES = 2000
LATENT = 64
AE_EPOCHS = 30
GCN_EPOCHS = 30
DEVICE = torch.device("cpu")  # portable and deterministic on the project PC
torch.set_num_threads(4)


class Autoencoder(nn.Module):
    def __init__(self, n_input: int, latent: int = LATENT):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_input, 256), nn.ReLU(),
                                     nn.Linear(256, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, 256), nn.ReLU(),
                                     nn.Linear(256, n_input))

    def forward(self, x):
        return self.decoder(self.encoder(x))


def load_data():
    f = np.load(ROOT / "outputs/data/cc200_fmri/dataset.npz", allow_pickle=True)
    t = np.load(ROOT / "outputs/data/cc200_t1/dataset.npz", allow_pickle=True)
    t_index = {int(s): i for i, s in enumerate(t["sub_id"])}
    pairs = [(i, t_index[int(s)]) for i, s in enumerate(f["sub_id"])
             if int(s) in t_index]
    fi, ti = np.asarray(pairs).T
    for key in ("y", "site"):
        if not np.array_equal(f[key][fi].astype(str), t[key][ti].astype(str)):
            raise ValueError(f"Matched fMRI/T1 {key} mismatch")
    X = np.tanh(f["X"][fi]).astype(np.float32)
    y = f["y"][fi].astype(int)
    site = f["site"][fi].astype(str)
    sub_id = f["sub_id"][fi].astype(int)
    dev = np.flatnonzero(site != "NYU")
    test = np.flatnonzero(site == "NYU")
    return X, y, site, sub_id, dev, test


def fit_encoder(X, train_idx, seed):
    """Fit variance selector, scaler and AE on training rows only."""
    train_x = X[train_idx]
    variance = np.var(train_x, axis=0)
    selected = np.argsort(variance)[-min(N_EDGES, X.shape[1]):]
    scaler = StandardScaler().fit(train_x[:, selected])
    z_train = np.clip(scaler.transform(train_x[:, selected]), -8, 8).astype(np.float32)
    torch.manual_seed(seed)
    model = Autoencoder(z_train.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    # Fixed epochs avoid selecting epochs with the validation labels. The AE is
    # unsupervised; this small validation subset is used only for reconstruction.
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(z_train))
    n_stop = max(1, int(round(0.1 * len(order))))
    stop_idx, fit_idx = order[:n_stop], order[n_stop:]
    if len(fit_idx) == 0:
        fit_idx = order
    best_loss, best_state, stale = float("inf"), None, 0
    for _ in range(AE_EPOCHS):
        model.train()
        for start in range(0, len(fit_idx), 128):
            ids = fit_idx[start:start + 128]
            xb = torch.from_numpy(z_train[ids]).to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), xb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val = torch.from_numpy(z_train[stop_idx]).to(DEVICE)
            val_loss = float(loss_fn(model(val), val).item())
        if val_loss < best_loss - 1e-5:
            best_loss, stale = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 5:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    selected_all = np.clip(scaler.transform(X[:, selected]), -8, 8).astype(np.float32)
    with torch.no_grad():
        latent = model.encoder(torch.from_numpy(selected_all).to(DEVICE)).cpu().numpy()
    return latent.astype(np.float32), {
        "selected_edges": selected, "scaler": scaler, "ae": model,
        "reconstruction_validation_mse": best_loss,
    }


def metric_row(name, split_name, fold, y_train, train_score, val_idx, y, score,
               site, train_idx):
    yp = (score >= 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y[val_idx], yp, labels=[0, 1]).ravel()
    return {
        "model": name, "validation_scheme": split_name, "fold": fold,
        "n_train": len(train_idx), "n_validation": len(val_idx),
        "training_accuracy": float(accuracy_score(y_train, train_score >= 0)),
        "validation_accuracy": float(accuracy_score(y[val_idx], yp)),
        "validation_balanced_accuracy": float(balanced_accuracy_score(y[val_idx], yp)),
        "validation_auc": float(roc_auc_score(y[val_idx], score)) if len(np.unique(y[val_idx])) == 2 else np.nan,
        "validation_sites": ";".join(sorted(set(site[val_idx]))),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def train_gcn(Z, y, site, train_idx, eval_idx, seed):
    """Fit on train labels, predict eval nodes in a site graph (transductive)."""
    node_idx = np.r_[train_idx, eval_idx]
    xx = torch.tensor(Z[node_idx], dtype=torch.float32, device=DEVICE)
    yy = torch.tensor(y[train_idx], dtype=torch.long, device=DEVICE)
    graph = make_graph(site[node_idx], DEVICE)
    torch.manual_seed(seed)
    model = PopulationGCN(Z.shape[1], hidden=16, dropout=0.6).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.02)
    criterion = nn.CrossEntropyLoss()
    for _ in range(GCN_EPOCHS):
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(xx, graph)
        loss = criterion(logits[:len(train_idx)], yy)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    with torch.no_grad():
        logits = model(xx, graph)
        scores = (logits[:, 1] - logits[:, 0]).cpu().numpy()
    return scores[:len(train_idx)], scores[len(train_idx):], model


def evaluate_split(split_name, fold, train_idx, val_idx, X, y, site, seed):
    Z, ae_bundle = fit_encoder(X, train_idx, seed)
    rows, pred_rows = [], []
    svm = SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced")
    svm.fit(Z[train_idx], y[train_idx])
    tr_s, va_s = svm.decision_function(Z[train_idx]), svm.decision_function(Z[val_idx])
    name = "Autoencoder latent + RBF-SVM"
    rows.append(metric_row(name, split_name, fold, y[train_idx], tr_s,
                           val_idx, y, va_s, site, train_idx))
    pred_rows.extend({"model": name, "validation_scheme": split_name,
                      "fold": fold, "row_index": int(i), "site": site[i],
                      "y_true": int(y[i]), "score": float(s), "y_pred": int(s >= 0)}
                     for i, s in zip(val_idx, va_s))
    train_gcn_score, val_gcn_score, _ = train_gcn(Z, y, site, train_idx,
                                                  val_idx, seed + 11)
    name = "Autoencoder latent + Population GCN"
    rows.append(metric_row(name, split_name, fold, y[train_idx],
                           train_gcn_score, val_idx, y, val_gcn_score,
                           site, train_idx))
    pred_rows.extend({"model": name, "validation_scheme": split_name,
                      "fold": fold, "row_index": int(i), "site": site[i],
                      "y_true": int(y[i]), "score": float(s), "y_pred": int(s >= 0)}
                     for i, s in zip(val_idx, val_gcn_score))
    return rows, pred_rows


def make_splits(y, site, dev):
    splits = []
    # Same-site-grouped five-fold CV used by the current project.
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (a, b) in enumerate(sgkf.split(np.zeros(len(dev)), y[dev], site[dev]), 1):
        splits.append(("site_grouped_5fold", fold, dev[a], dev[b]))
    # Leave one entire non-NYU acquisition site out at a time.
    for fold, held_site in enumerate(sorted(set(site[dev])), 1):
        val = dev[site[dev] == held_site]
        tr = dev[site[dev] != held_site]
        if len(np.unique(y[val])) == 2 and len(np.unique(y[tr])) == 2:
            splits.append(("leave_one_site_out", fold, tr, val))
    # Participant-level stratified split: useful comparison, but not site-independent.
    tr, va = train_test_split(dev, test_size=0.2, random_state=SEED,
                              stratify=y[dev])
    splits.append(("random_stratified_80_20", 1, np.asarray(tr), np.asarray(va)))
    return splits


def save_figures(summary, final_df, test_predictions):
    """Write compact accuracy, ROC, and confusion-matrix figures."""
    schemes = ["site_grouped_5fold", "leave_one_site_out",
               "random_stratified_80_20"]
    models = ["Autoencoder latent + RBF-SVM",
              "Autoencoder latent + Population GCN"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(schemes)); width = .34
    colors = ["#4472C4", "#ED7D31"]
    for j, model_name in enumerate(models):
        vals = []
        for scheme in schemes:
            r = summary[(summary.model == model_name) &
                        (summary.validation_scheme == scheme)]
            vals.append(float(r.validation_accuracy_mean.iloc[0]) * 100 if len(r) else np.nan)
        bars = ax.bar(x + (j - .5) * width, vals, width,
                      label=model_name.replace("Autoencoder latent + ", "AE + "),
                      color=colors[j])
        ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=8)
    for j, model_name in enumerate(models):
        val = float(final_df.loc[final_df.model == model_name,
                                 "nyu_test_accuracy"].iloc[0]) * 100
        ax.axhline(val, color=colors[j], linestyle="--", alpha=.75,
                   label=f"{model_name.replace('Autoencoder latent + ', 'AE + ')} NYU test: {val:.1f}%")
    ax.set_xticks(x, ["Site-grouped\n5-fold", "Leave-one-site-out\n19 sites",
                      "Random stratified\n80:20 (one split)"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Autoencoder hybrid validation and held-out NYU accuracy")
    ax.grid(axis="y", alpha=.2)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "validation_and_nyu_accuracy.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4))
    for ax, model_name in zip(axes, models):
        p = test_predictions[test_predictions.model == model_name]
        cm = confusion_matrix(p.y_true.astype(int), p.y_pred.astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        ax.set(title=model_name.replace("Autoencoder latent + ", "AE + "),
               xticks=[0, 1], xticklabels=["TD", "ASD"],
               yticks=[0, 1], yticklabels=["TD", "ASD"],
               xlabel="Predicted", ylabel="Actual")
        for (i, j), n in np.ndenumerate(cm):
            ax.text(j, i, str(int(n)), ha="center", va="center",
                    color="white" if n > cm.max() * .55 else "black")
    fig.suptitle("Held-out NYU confusion matrices")
    fig.tight_layout()
    fig.savefig(OUT / "nyu_confusion_matrices.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for model_name in models:
        p = test_predictions[test_predictions.model == model_name]
        yv, sv = p.y_true.astype(int).to_numpy(), p.score.astype(float).to_numpy()
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(yv, sv)
        auc = roc_auc_score(yv, sv)
        ax.plot(fpr, tpr, lw=2,
                label=f"{model_name.replace('Autoencoder latent + ', 'AE + ')} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="Held-out NYU ROC curves", xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=.2); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "nyu_roc_curves.png", dpi=180)
    plt.close(fig)


def main():
    X, y, site, sub_id, dev, test = load_data()
    print(f"Matched cohort: {len(y)} (development={len(dev)}, NYU test={len(test)}); device={DEVICE}", flush=True)
    rows, predictions = [], []
    for split_name, fold, tr, va in make_splits(y, site, dev):
        print(f"{split_name} fold {fold}: train={len(tr)} validation={len(va)}", flush=True)
        r, p = evaluate_split(split_name, fold, tr, va, X, y, site,
                              SEED + fold + len(rows))
        rows.extend(r); predictions.extend(p)
        pd.DataFrame(rows).to_csv(OUT / "validation_fold_metrics_progress.csv", index=False)
    folds = pd.DataFrame(rows)
    folds.to_csv(OUT / "validation_fold_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(OUT / "validation_predictions.csv", index=False)

    # Final fits: all non-NYU participants only. NYU labels are used only for scoring.
    Z, bundle = fit_encoder(X, dev, SEED + 9000)
    final = []
    svm = SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced")
    svm.fit(Z[dev], y[dev])
    svm_tr, svm_te = svm.decision_function(Z[dev]), svm.decision_function(Z[test])
    gcn_tr, gcn_te, gcn_model = train_gcn(Z, y, site, dev, test, SEED + 9001)
    for name, train_score, test_score in [
        ("Autoencoder latent + RBF-SVM", svm_tr, svm_te),
        ("Autoencoder latent + Population GCN", gcn_tr, gcn_te),
    ]:
        yp = (test_score >= 0).astype(int)
        tn, fp, fn, tp = confusion_matrix(y[test], yp, labels=[0, 1]).ravel()
        final.append({"model": name, "n_train": len(dev), "n_test": len(test),
                      "training_accuracy": float(accuracy_score(y[dev], train_score >= 0)),
                      "nyu_test_accuracy": float(accuracy_score(y[test], yp)),
                      "nyu_test_balanced_accuracy": float(balanced_accuracy_score(y[test], yp)),
                      "nyu_test_auc": float(roc_auc_score(y[test], test_score)),
                      "nyu_sensitivity": float(tp / max(tp + fn, 1)),
                      "nyu_specificity": float(tn / max(tn + fp, 1)),
                      "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    final_df = pd.DataFrame(final)
    final_df.to_csv(OUT / "nyu_test_metrics.csv", index=False)
    test_rows = []
    for model_name, score in [("Autoencoder latent + RBF-SVM", svm_te),
                              ("Autoencoder latent + Population GCN", gcn_te)]:
        test_rows.extend({"model": model_name, "sub_id": int(sub_id[i]),
                          "site": site[i], "y_true": int(y[i]),
                          "score": float(s), "y_pred": int(s >= 0)}
                         for i, s in zip(test, score))
    test_predictions = pd.DataFrame(test_rows)
    test_predictions.to_csv(OUT / "nyu_test_predictions.csv", index=False)
    summary = (folds.groupby(["model", "validation_scheme"], sort=False)
               .agg(n_folds=("fold", "nunique"), training_accuracy_mean=("training_accuracy", "mean"),
                    validation_accuracy_mean=("validation_accuracy", "mean"),
                    validation_accuracy_sd=("validation_accuracy", "std"),
                    validation_balanced_accuracy_mean=("validation_balanced_accuracy", "mean"),
                    validation_auc_mean=("validation_auc", "mean"),
                    mean_train_validation_gap=("training_accuracy", "mean"))
               .reset_index())
    summary["mean_train_validation_gap"] -= summary["validation_accuracy_mean"]
    summary.to_csv(OUT / "validation_summary.csv", index=False)
    save_figures(summary, final_df, test_predictions)
    # Preserve final inference components separately for both models.
    joblib.dump({"selected_edges": bundle["selected_edges"], "scaler": bundle["scaler"],
                 "autoencoder_state_dict": {k: v.cpu() for k, v in bundle["ae"].state_dict().items()},
                 "latent_features": LATENT, "selected_edge_count": N_EDGES,
                 "classifier": svm, "c": 1.0,
                 "input_transform": "tanh(CC200 correlation edges)"},
                MODEL_DIR / "autoencoder_rbf_svm.joblib", compress=3)
    torch.save({"selected_edges": bundle["selected_edges"], "scaler_mean": bundle["scaler"].mean_,
                "scaler_scale": bundle["scaler"].scale_,
                "autoencoder_state_dict": {k: v.cpu() for k, v in bundle["ae"].state_dict().items()},
                "gcn_state_dict": gcn_model.state_dict(), "gcn_hidden": 16,
                "gcn_dropout": 0.6, "latent_features": LATENT,
                "selected_edge_count": N_EDGES}, MODEL_DIR / "autoencoder_population_gcn.pt")
    protocol = {
        "matched_cohort_n": int(len(y)), "development_non_nyu_n": int(len(dev)),
        "nyu_test_n": int(len(test)), "nyu_labels_used_for_training_or_selection": False,
        "validation": ["site-grouped 5-fold CV", "leave-one-site-out CV",
                       "stratified participant-level 80:20 split"],
        "autoencoder": {"input": "CC200 fMRI connectivity edges after tanh transform",
                        "training_only_variance_selection": N_EDGES,
                        "latent_dimensions": LATENT,
                        "architecture": "2000-256-64-256-2000 MLP autoencoder",
                        "early_stopping": "training-only random 10% reconstruction holdout"},
        "svm": "RBF SVM on AE latent features, C=1.0, class_weight=balanced",
        "gcn": "Population GCN on AE latent features; site-similarity graph, train labels only; transductive node features/site graph",
        "important_caveat": "Random participant split allows the same site in train and validation; use leave-one-site-out as the strict site-transfer estimate. These are new experiments and should not be mixed with the original selected RFE-SVM score without stating the different feature pipeline."
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    readme = """# Autoencoder hybrid experiment\n\nThis experiment adds an unsupervised autoencoder before an RBF-SVM and before a population GCN. It uses the same matched fMRI/T1 cohort as the current comparison: 814 non-NYU participants for model development and 175 NYU participants held out for final scoring. NYU labels are not used to train or choose settings.\n\n## Validation designs\n\n- Site-grouped five-fold cross-validation (the current validation protocol).\n- Leave-one-site-out validation (each non-NYU acquisition site is held out in turn).\n- Stratified random 80:20 participant split (included as a comparison; train and validation can contain participants from the same site).\n\n## Feature/model pipeline\n\nThe 19,900 CC200 connectivity edges are transformed with tanh. Within each training split, the 2,000 highest-variance edges are selected and standardized. An MLP autoencoder compresses these to 64 latent features. One classifier is an RBF-SVM (C=1); the other is the population GCN using acquisition site to build its graph. The autoencoder and edge selection are refit inside each split using training participants only.\n\nThe GCN is transductive: validation/test participants' feature vectors and site labels are present as unlabeled graph nodes during prediction. Their diagnostic labels do not enter model fitting.\n\n## Files\n\n- `validation_summary.csv`: mean training/validation metrics for each model and validation design.\n- `validation_fold_metrics.csv`: each fold's metrics.\n- `validation_predictions.csv`: participant-level validation predictions.\n- `nyu_test_metrics.csv` and `nyu_test_predictions.csv`: held-out NYU results.\n- `protocol.json`: machine-readable experiment definition and caveats.\n- `models/autoencoder_hybrids/`: fitted final-model artifacts.\n\nRandom-split validation is usually easier than site-held-out validation and should not be presented as evidence of cross-site generalization. NYU has appeared in prior project analyses; although it is held out within this experiment, it is not globally untouched across the entire project history.\n"""
    (OUT / "README.md").write_text(readme)
    print("\nVALIDATION SUMMARY\n" + summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)
    print("\nNYU HELD-OUT TEST\n" + final_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)
    print(f"\nSaved results: {OUT}\nSaved models: {MODEL_DIR}", flush=True)


if __name__ == "__main__":
    main()
