"""Leakage-free ASD vs TD classification.
One row = one subject. Everything data-dependent (tangent reference, confound regression, scaling,
feature selection / PCA, hyperparameter tuning) is fitted inside each training fold only.

  python codes/classify_models.py --mode kfold --model lr                       # Pearson features (default)
  python codes/classify_models.py --mode loso  --model lr                       # leave-one-site-out
  python codes/classify_models.py --mode kfold --baseline                       # nuisance-only sanity check
  python codes/classify_models.py --mode kfold --features tangent               # needs: codes/build_fmri_dataset.py --tangent
  python codes/classify_models.py --mode kfold --reduce anova --k 2000          # univariate selection inside folds
  python codes/classify_models.py --mode kfold --reduce pca   --k 150
"""
import argparse, json, os
from pathlib import Path
os.environ.setdefault("PYTHONWARNINGS", "ignore")   # joblib workers inherit this
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegressionCV
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix
from config import OUT_DIR, PLOT_DIR
from plots import plot_roc, plot_confusion
from tangent import TangentTransformer

class ConfoundResidualizer(BaseEstimator, TransformerMixin):
    """Regress the last n_conf columns out of the remaining columns (fit on train only)."""
    def __init__(self, n_conf=0):
        self.n_conf = n_conf
    def _split(self, X):
        return X[:, :-self.n_conf], X[:, -self.n_conf:]
    def fit(self, X, y=None):
        if self.n_conf == 0: return self
        F, C = self._split(X)
        self.m_, self.s_ = C.mean(0), C.std(0) + 1e-8
        D = np.c_[np.ones(len(C)), (C - self.m_) / self.s_]
        self.beta_ = np.linalg.lstsq(D, F, rcond=None)[0]
        return self
    def transform(self, X):
        if self.n_conf == 0: return X
        F, C = self._split(X)
        D = np.c_[np.ones(len(C)), (C - self.m_) / self.s_]
        return F - D @ self.beta_

def make_model(name, n_conf, features="pearson", n_roi=None, reduce="none", k=1000):
    Cs = np.logspace(-5, -1, 5)
    if name == "lr":
        clf = LogisticRegressionCV(Cs=Cs, cv=3, scoring="roc_auc", max_iter=300, class_weight="balanced")
    else:
        clf = GridSearchCV(LinearSVC(dual="auto", max_iter=5000, class_weight="balanced"), {"C": Cs}, cv=3, scoring="roc_auc")
    steps = []
    if features == "tangent":
        steps.append(("tan", TangentTransformer(n_roi, n_conf)))
    steps += [("resid", ConfoundResidualizer(n_conf)), ("scale", StandardScaler())]
    if reduce == "anova": steps.append(("sel", SelectKBest(f_classif, k=k)))
    if reduce == "pca":   steps.append(("pca", PCA(n_components=k, random_state=0)))
    return Pipeline(steps + [("clf", clf)])

def fit_fold(name, n_conf, X, y, tr, te, **kw):
    m = make_model(name, n_conf, **kw).fit(X[tr], y[tr])
    return te, m.decision_function(X[te])

def summarize(y, s, n_boot=1000, seed=0):
    pred = (s > 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    out = dict(auc=roc_auc_score(y, s), bal_acc=balanced_accuracy_score(y, pred),
               sensitivity=tp / (tp + fn), specificity=tn / (tn + fp), n=int(len(y)))
    rng, a, b = np.random.default_rng(seed), [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2: continue
        a.append(roc_auc_score(y[i], s[i])); b.append(balanced_accuracy_score(y[i], pred[i]))
    out["auc_ci95"] = list(np.percentile(a, [2.5, 97.5]))
    out["bal_acc_ci95"] = list(np.percentile(b, [2.5, 97.5]))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["kfold", "loso"], default="kfold")
    ap.add_argument("--model", choices=["lr", "svm"], default="lr")
    ap.add_argument("--features", choices=["pearson", "tangent"], default="pearson")
    ap.add_argument("--reduce", choices=["none", "anova", "pca"], default="none")
    ap.add_argument("--k", type=int, default=2000, help="features kept (anova) or components (pca)")
    ap.add_argument("--baseline", action="store_true", help="nuisance-only model")
    ap.add_argument("--no-covars", action="store_true", help="skip confound regression")
    ap.add_argument("--tag", default="", help="extra suffix for output files")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset-path", default=None,
                    help="alternate dataset.npz (must contain X,y,site,age,sex,sub_id; optional fd)")
    ap.add_argument("--out-dir", default=None, help="output directory (defaults to configured OUT_DIR)")
    a = ap.parse_args()

    out_dir = Path(a.out_dir) if a.out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(a.dataset_path or OUT_DIR / "dataset.npz", allow_pickle=True)
    X, y, site = d["X"], d["y"], d["site"]
    site_dum = pd.get_dummies(pd.Series(site)).values.astype(float)
    # in LOSO the held-out site is unseen, so site dummies can't be used
    fd = d["fd"] if "fd" in d.files else np.zeros(len(y))
    base_covars = [d["age"], d["sex"], fd]
    if "etiv" in d.files:
        base_covars.append(d["etiv"])
    C = np.c_[*base_covars] if a.mode == "loso" else np.c_[*base_covars, site_dum]
    kw = dict(features="pearson", n_roi=None, reduce=a.reduce, k=a.k)
    if a.baseline:
        Xf, n_conf, kw = C, 0, dict(features="pearson", reduce="none")
    elif a.no_covars:
        Xf, n_conf = X, 0
    elif a.features == "tangent":
        covs = np.load(OUT_DIR / "covs.npy")
        assert len(covs) == len(y), "covs.npy does not match dataset.npz: rerun codes/build_fmri_dataset.py --tangent"
        kw["features"], kw["n_roi"] = "tangent", covs.shape[1]
        Xf, n_conf = np.c_[covs.reshape(len(y), -1), C].astype(np.float32), C.shape[1]
    else:
        Xf, n_conf = np.c_[X, C], C.shape[1]

    if a.mode == "kfold":
        splits = list(StratifiedKFold(10, shuffle=True, random_state=a.seed).split(Xf, y))
    else:
        splits = list(LeaveOneGroupOut().split(Xf, y, site))

    res = Parallel(n_jobs=a.jobs, verbose=5)(
        delayed(fit_fold)(a.model, n_conf, Xf, y, tr, te, **kw) for tr, te in splits)
    scores = np.zeros(len(y))
    for te, s in res: scores[te] = s

    tag = (f"{a.mode}_{a.model}" + ("_baseline" if a.baseline else "") + ("_nocovars" if a.no_covars else "")
           + ("_tangent" if (a.features == "tangent" and not a.baseline) else "")
           + (f"_{a.reduce}{a.k}" if (a.reduce != "none" and not a.baseline) else "") + (f"_{a.tag}" if a.tag else ""))
    summary = {"pooled": summarize(y, scores)}
    if a.mode == "loso":
        per = {}
        for s_ in np.unique(site):
            m = site == s_
            if len(np.unique(y[m])) == 2 and m.sum() >= 20:
                per[s_] = dict(n=int(m.sum()), auc=roc_auc_score(y[m], scores[m]))
        summary["per_site"] = per
        summary["mean_site_auc"] = float(np.mean([v["auc"] for v in per.values()]))
    print(json.dumps(summary, indent=2))
    json.dump(summary, open(out_dir / f"results_{tag}.json", "w"), indent=2)
    pd.DataFrame(dict(sub_id=d["sub_id"], site=site, y=y, score=scores)).to_csv(
        out_dir / f"predictions_{tag}.csv", index=False)
    plot_roc(y, {tag: scores}, plot_dir / f"roc_{tag}.png", f"ROC, {tag}")
    plot_confusion(y, scores, plot_dir / f"confusion_{tag}.png", f"Confusion, {tag}")

if __name__ == "__main__":
    main()
