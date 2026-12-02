"""Time series -> QC -> Pearson connectivity features -> dataset.npz
Pearson per subject uses no information from other subjects, so doing it here is leak-free."""
import sys
import numpy as np, pandas as pd
from scipy import stats
from nilearn.connectome import ConnectivityMeasure
from config import *

pheno = pd.read_csv(PHENO_CSV).set_index("SUB_ID")
rows, series = [], []
for f in sorted(TS_DIR.glob("sub-*.npz")):
    sid = int(f.stem.split("-")[1])
    if sid not in pheno.index:
        continue
    d = np.load(f)
    ts = d["ts"]
    ok_roi = (ts.std(0) > 1e-6).mean()
    p = pheno.loc[sid]
    rows.append(dict(sub_id=sid, site=p.SITE_ID, y=int(p.DX_GROUP == 1),   # ASD=1, TD=0
                     age=p.AGE_AT_SCAN, sex=int(p.SEX == 2),
                     fd=float(d["mean_fd"]), n_kept=int(d["n_kept"]), ok_roi=ok_roi))
    series.append(ts)

df = pd.DataFrame(rows)
keep = (df.fd <= MAX_MEAN_FD) & (df.n_kept >= MIN_VOLUMES) & (df.ok_roi >= 0.95)
print(f"{len(df)} subjects with time series, {keep.sum()} pass QC "
      f"(FD<={MAX_MEAN_FD}, vols>={MIN_VOLUMES})")
df = df[keep].reset_index(drop=True)
series = [s for s, k in zip(series, keep) if k]
df["age"] = df.age.fillna(df.age.median())

conn = ConnectivityMeasure(kind="correlation", vectorize=True, discard_diagonal=True)
X = conn.fit_transform(series)
X = np.arctanh(np.clip(np.nan_to_num(X), -0.999999, 0.999999)).astype(np.float32)

print("\nGroup sizes:\n", df.y.map({1: "ASD", 0: "TD"}).value_counts())
print("\nSubjects per site x group:\n", pd.crosstab(df.site, df.y).rename(columns={0: "TD", 1: "ASD"}))
for c in ["age", "fd", "n_kept"]:
    a, b = df[df.y == 1][c], df[df.y == 0][c]
    print(f"{c}: ASD {a.mean():.2f} vs TD {b.mean():.2f}  (t-test p={stats.ttest_ind(a, b).pvalue:.3g})")
chi = stats.chi2_contingency(pd.crosstab(df.sex, df.y))[1]
print(f"sex (female fraction): ASD {df[df.y==1].sex.mean():.2f} vs TD {df[df.y==0].sex.mean():.2f} (chi2 p={chi:.3g})")

np.savez(OUT_DIR / "dataset.npz", X=X, y=df.y.values, site=df.site.values.astype(str),
         age=df.age.values, sex=df.sex.values, fd=df.fd.values, sub_id=df.sub_id.values)
df.to_csv(OUT_DIR / "subjects_after_qc.csv", index=False)
print("saved", OUT_DIR / "dataset.npz", X.shape)

if "--tangent" in sys.argv:      # per-subject shrunk covariance (subject-level, leak-free) for tangent features
    from sklearn.covariance import LedoitWolf
    covs = []
    for ts in series:
        sd = ts.std(0); z = (ts - ts.mean(0)) / np.where(sd > 1e-8, sd, 1.0)
        covs.append(LedoitWolf().fit(z).covariance_.astype(np.float32))
    np.save(OUT_DIR / "covs.npy", np.stack(covs))
    print("saved", OUT_DIR / "covs.npy", np.stack(covs).shape)
