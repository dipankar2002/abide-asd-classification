"""Population-graph GCN for ABIDE, using same-site edges and fold-safe MRI RFE.

This is a reproducible, transductive GCN baseline inspired by Dong et al. (2025).
The graph uses acquisition-site edges, while diagnosis labels are used only for
training nodes. In LOSO, held-out-site nodes have no cross-site edges to train.
"""
import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_selection import RFE
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn

rep = import_module("dong_hbm_replication")
torch.set_num_threads(4)


def make_graph(site, device):
    """Sparse symmetric normalized adjacency for same-site subject links."""
    site = np.asarray(site).astype(str)
    n = len(site)
    # Site is an externally known acquisition variable. Add self-loops.
    same = site[:, None] == site[None, :]
    rows, cols = np.where(same)
    values = np.ones(len(rows), dtype=np.float32)
    deg = np.bincount(rows, weights=values, minlength=n).astype(np.float32)
    values = values / np.sqrt(deg[rows] * deg[cols])
    indices = torch.tensor(np.vstack([rows, cols]), dtype=torch.long, device=device)
    vals = torch.tensor(values, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(indices, vals, (n, n), device=device).coalesce()


class PopulationGCN(nn.Module):
    def __init__(self, n_features, hidden=128, dropout=0.5):
        super().__init__()
        self.fc1 = nn.Linear(n_features, hidden)
        self.self1 = nn.Linear(n_features, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 2)
        self.skip_out = nn.Linear(n_features, 2)
        self.dropout = dropout

    def forward(self, x, adj):
        # Keep the participant's own signal with explicit residual paths;
        # graph-only averaging was over-smoothing the site cliques.
        h = torch.relu(torch.sparse.mm(adj, self.fc1(x)) + self.self1(x))
        h = nn.functional.dropout(h, p=self.dropout, training=self.training)
        h = torch.relu(torch.sparse.mm(adj, self.fc2(h)) + h)
        h = nn.functional.dropout(h, p=self.dropout, training=self.training)
        return self.out(h) + self.skip_out(x)


def select_features(fmri, t1, y, tr, modality, kf, kt):
    parts_tr, parts_all = [], []
    counts = {}
    if modality in ("fmri", "fusion"):
        scaler = StandardScaler().fit(fmri[tr])
        ztr, zall = scaler.transform(fmri[tr]), scaler.transform(fmri)
        rfe = RFE(RidgeClassifier(solver="lsqr"), n_features_to_select=kf, step=0.5)
        rfe.fit(ztr, y[tr])
        parts_tr.append(rfe.transform(ztr)); parts_all.append(rfe.transform(zall))
        counts["fmri"] = kf
    if modality in ("t1", "fusion"):
        scaler = StandardScaler().fit(t1[tr])
        ztr, zall = scaler.transform(t1[tr]), scaler.transform(t1)
        rfe = RFE(RidgeClassifier(solver="lsqr"), n_features_to_select=kt, step=0.5)
        rfe.fit(ztr, y[tr])
        parts_tr.append(rfe.transform(ztr)); parts_all.append(rfe.transform(zall))
        counts["t1"] = kt
    return np.concatenate(parts_tr, axis=1).astype(np.float32), np.concatenate(parts_all, axis=1).astype(np.float32), counts


def stratified_site_validation(site, y, tr, seed):
    groups = np.asarray(site)[tr].astype(str)
    ytr = y[tr]
    for attempt in range(100):
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2,
                                     random_state=seed + attempt)
        fit_local, val_local = next(splitter.split(np.zeros(len(tr)), ytr, groups))
        fit_idx, val_idx = tr[fit_local], tr[val_local]
        if len(np.unique(y[val_idx])) == 2 and len(np.unique(y[fit_idx])) == 2:
            return fit_idx, val_idx
    # Fallback participant split, still limited to outer training subjects.
    rng = np.random.default_rng(seed)
    fit, val = [], []
    for label in (0, 1):
        inds = tr[y[tr] == label].copy(); rng.shuffle(inds)
        nval = max(1, round(0.2 * len(inds)))
        val.extend(inds[:nval]); fit.extend(inds[nval:])
    return np.asarray(fit), np.asarray(val)


def train_one(X, y, site, fit_idx, val_idx, seed, epochs, patience, device):
    torch.manual_seed(seed)
    # The graph is constructed using site labels only; val labels are used only
    # to select stopping epoch, never for gradient updates.
    adj = make_graph(site, device)
    xt = torch.tensor(X, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.long, device=device)
    fit_t = torch.tensor(fit_idx, dtype=torch.long, device=device)
    val_t = torch.tensor(val_idx, dtype=torch.long, device=device)
    model = PopulationGCN(X.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()
    best_auc, best_state, best_epoch, stale = -1, None, 0, 0
    for epoch in range(1, epochs + 1):
        model.train(); optimizer.zero_grad()
        logits = model(xt, adj)
        loss = criterion(logits[fit_t], yt[fit_t])
        loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(xt, adj)[val_t]
            val_score = (val_logits[:, 1] - val_logits[:, 0]).detach().cpu().numpy()
        auc = roc_auc_score(y[val_idx], val_score)
        if auc > best_auc + 1e-5:
            best_auc, best_epoch, stale = auc, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(xt, adj)
        score = (logits[:, 1] - logits[:, 0]).detach().cpu().numpy()
    return score, best_epoch, float(best_auc)


def refit_full_outer_train(X, y, site, train_idx, seed, epochs, device):
    """Refit from scratch on every outer-training participant after early stopping."""
    torch.manual_seed(seed)
    adj = make_graph(site, device)
    xt = torch.tensor(X, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.long, device=device)
    train_t = torch.tensor(train_idx, dtype=torch.long, device=device)
    model = PopulationGCN(X.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()
    for _ in range(max(1, epochs)):
        model.train(); optimizer.zero_grad()
        logits = model(xt, adj)
        loss = criterion(logits[train_t], yt[train_t])
        loss.backward(); optimizer.step()
    model.eval()
    with torch.no_grad():
        logits = model(xt, adj)
        return (logits[:, 1] - logits[:, 0]).detach().cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fmri", default="outputs/data/cc200_fmri/dataset.npz")
    ap.add_argument("--t1", default="outputs/data/cc200_t1/dataset.npz")
    ap.add_argument("--modality", choices=["fmri", "t1", "fusion"], default="fmri")
    ap.add_argument("--split", choices=["site_stratified_5fold", "loso"], default="site_stratified_5fold")
    ap.add_argument("--out-dir", default="outputs/experiments/population_gcn")
    ap.add_argument("--k-fmri", type=int, default=4000)
    ap.add_argument("--k-t1", type=int, default=800)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    f, t = np.load(args.fmri, allow_pickle=True), np.load(args.t1, allow_pickle=True)
    ti = {int(s): i for i, s in enumerate(t["sub_id"])}
    pairs = [(i, ti[int(s)]) for i, s in enumerate(f["sub_id"]) if int(s) in ti]
    fi, tj = np.asarray(pairs).T
    for key in ("y", "site"):
        if not np.array_equal(f[key][fi].astype(str), t[key][tj].astype(str)):
            ap.error(f"{key} mismatch between matched datasets")
    y, site, ids = f["y"][fi].astype(int), f["site"][fi].astype(str), f["sub_id"][fi]
    Xf = np.tanh(f["X"][fi]).astype(np.float32)
    Xt = t["X"][tj].astype(np.float32)
    if args.modality in ("fmri", "fusion") and args.k_fmri > Xf.shape[1]:
        ap.error("--k-fmri exceeds available fMRI features")
    if args.modality in ("t1", "fusion") and args.k_t1 > Xt.shape[1]:
        ap.error("--k-t1 exceeds available T1 features")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; participants: {len(y)}; modality: {args.modality}", flush=True)

    splits = rep.get_splits(site, y, args.split, args.seed)
    scores = np.full(len(y), np.nan); fold_rows = []
    for fold, (tr, te) in enumerate(splits, 1):
        fit_idx, val_idx = stratified_site_validation(site, y, tr, args.seed + fold)
        _, Xinner, _ = select_features(Xf, Xt, y, fit_idx, args.modality,
                                        args.k_fmri, args.k_t1)
        _, best_epoch, val_auc = train_one(
            Xinner, y, site, fit_idx, val_idx, args.seed + fold, args.epochs,
            args.patience, device)
        # Once early stopping chooses an epoch count, re-fit preprocessing and
        # the GCN on all outer-training labels before predicting the test fold.
        _, Xall, counts = select_features(Xf, Xt, y, tr, args.modality,
                                          args.k_fmri, args.k_t1)
        score = refit_full_outer_train(Xall, y, site, tr,
                                       args.seed + 1000 + fold, best_epoch, device)
        scores[te] = score[te]
        auc = roc_auc_score(y[te], scores[te])
        fold_rows.append({"fold": fold, "n_test": int(len(te)), "test_auc": float(auc),
                          "best_epoch": best_epoch, "inner_validation_auc": val_auc,
                          "selected_features": counts, "held_out_sites": sorted(set(site[te]))})
        print(f"fold {fold}/{len(splits)}: test n={len(te)}, AUC={auc:.3f}, epoch={best_epoch}", flush=True)

    done = np.isfinite(scores); pred = (scores >= 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y[done], pred[done], labels=[0, 1]).ravel()
    summary = {
        "model": "residual population GCN, site-similarity graph; fold-wise Ridge-RFE; inner site validation for early stopping; refit on all outer-training participants",
        "transductive": True,
        "split": args.split, "modality": args.modality, "n": int(done.sum()),
        "n_asd": int(y[done].sum()), "n_td": int((y[done] == 0).sum()),
        "accuracy": float(accuracy_score(y[done], pred[done])),
        "auc": float(roc_auc_score(y[done], scores[done])),
        "balanced_accuracy": float(balanced_accuracy_score(y[done], pred[done])),
        "sensitivity": float(tp / max(tp + fn, 1)), "specificity": float(tn / max(tn + fp, 1)),
        "folds": fold_rows,
        "caveat": "Same-site population graph is transductive. Site-stratified folds contain shared sites across train and test; LOSO is the stricter transfer evaluation. The validation set is selected from outer-training sites only."
    }
    out = Path(args.out_dir) / args.split / args.modality
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.DataFrame({"sub_id": ids[done], "site": site[done], "y": y[done], "score": scores[done]}).to_csv(out / "predictions.csv", index=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "folds"}, indent=2))
    print(f"Saved results to {out}")


if __name__ == "__main__":
    main()
