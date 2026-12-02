"""Download ABIDE I ROI time series (Preprocessed Connectomes Project, CPAC pipeline)
and save one .npz per subject. These come from the same scans/subjects as your raw data,
but are already motion-corrected, registered and band-pass filtered, so no fMRIPrep needed.
quality_checked=False -> keep all subjects; we do our own motion QC in step 04."""
import numpy as np
from nilearn.datasets import fetch_abide_pcp
from config import *

PCP_DIR.mkdir(parents=True, exist_ok=True)
deriv = f"rois_{ATLAS}"
abide = fetch_abide_pcp(data_dir=str(PCP_DIR), pipeline=PIPELINE,
                        band_pass_filtering=BAND_PASS, global_signal_regression=GSR,
                        derivatives=[deriv], quality_checked=False, verbose=1)
pheno, rois = abide["phenotypic"].reset_index(drop=True), abide[deriv]
assert len(pheno) == len(rois), (len(pheno), len(rois))

n = 0
for ts, (_, row) in zip(rois, pheno.iterrows()):
    ts = np.asarray(ts, dtype=np.float32)
    if ts.ndim != 2 or ts.shape[0] < 10:
        continue
    sid = int(row["SUB_ID"])
    np.savez(TS_DIR / f"sub-{sid}.npz", ts=ts, mean_fd=float(row["func_mean_fd"]),
             n_total=ts.shape[0], n_kept=ts.shape[0], tr=np.nan)
    n += 1
print(f"saved {n} subjects, {ts.shape[1]} ROIs each -> {TS_DIR}")
pheno.to_csv(OUT_DIR / "pcp_phenotypic.csv", index=False)
