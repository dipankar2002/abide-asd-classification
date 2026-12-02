"""Build an ABIDE I structural feature matrix from FreeSurfer statistics.

The `simple` feature set preserves the earlier 210-feature analysis. The
`dong_hbm` set extracts the 1,417 FreeSurfer features described by Dong et al.
(68 Desikan-Killiany cortical regions × 9 measures, plus 115 subcortical/white
matter regions × 7 measures). eTIV is retained as a fold-wise covariate.
"""
import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from config import PHENO_CSV, PROJECT_DIR


def read_fs_stats(path: Path, measures: set[str]) -> tuple[dict[str, float], dict[str, float]]:
    """Read selected columns from a FreeSurfer stats table and global measures."""
    headers = None
    features: dict[str, float] = {}
    globals_: dict[str, float] = {}
    for raw in path.read_text(errors="replace").splitlines():
        line = raw.strip()
        if line.startswith("# Measure"):
            # FreeSurfer format: # Measure <key>, <description>, <value>, <units>
            fields = [x.strip() for x in line[len("# Measure"):].split(",")]
            if len(fields) >= 3:
                try:
                    globals_[fields[0]] = float(fields[-2])
                except ValueError:
                    pass
        elif line.startswith("# ColHeaders"):
            headers = line[len("# ColHeaders"):].split()
        elif line and not line.startswith("#") and headers:
            values = line.split()
            if len(values) != len(headers):
                continue
            row = dict(zip(headers, values))
            region = row.get("StructName")
            if not region:
                continue
            for key in measures.intersection(row):
                try:
                    features[f"{path.name.removesuffix('.stats')}.{region}.{key}"] = float(row[key])
                except ValueError:
                    continue
    return features, globals_


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subjects-dir", default=None,
                    help="FreeSurfer SUBJECTS_DIR (or set ABIDE_FS_SUBJECTS_DIR)")
    ap.add_argument("--out-dir", default=None, help="defaults to <project>/outputs/data/cc200_t1")
    ap.add_argument("--feature-set", choices=["simple", "dong_hbm"], default="simple")
    ap.add_argument("--min-features", type=int, default=None,
                    help="minimum shared non-missing features; defaults to 100 or 1417 by feature set")
    args = ap.parse_args()
    subjects_dir_arg = args.subjects_dir or os.environ.get("ABIDE_FS_SUBJECTS_DIR")
    if not subjects_dir_arg:
        ap.error("provide --subjects-dir or set ABIDE_FS_SUBJECTS_DIR")
    subjects_dir = Path(subjects_dir_arg)
    if not subjects_dir.is_dir():
        ap.error(f"FreeSurfer SUBJECTS_DIR does not exist: {subjects_dir}")
    out_dir = Path(args.out_dir) if args.out_dir else PROJECT_DIR / "outputs/data/cc200_t1"
    out_dir.mkdir(parents=True, exist_ok=True)

    pheno = pd.read_csv(PHENO_CSV).drop_duplicates("SUB_ID").set_index("SUB_ID")
    records, skipped = [], []
    if args.feature_set == "dong_hbm":
        roi_measures = {"NVoxels", "Volume_mm3", "normMean", "normStdDev",
                        "normMin", "normMax", "normRange"}
        cortical_measures = {"NumVert", "SurfArea", "GrayVol", "ThickAvg",
                             "ThickStd", "MeanCurv", "GausCurv", "FoldInd", "CurvInd"}
        measure_sets = {
            "aseg.stats": roi_measures,
            "wmparc.stats": roi_measures,
            "lh.aparc.stats": cortical_measures,
            "rh.aparc.stats": cortical_measures,
        }
        min_features = args.min_features or 1417
    else:
        measure_sets = {
            "aseg.stats": {"Volume_mm3"},
            "lh.aparc.stats": {"GrayVol", "SurfArea", "ThickAvg"},
            "rh.aparc.stats": {"GrayVol", "SurfArea", "ThickAvg"},
        }
        min_features = args.min_features or 100
    for subj_dir in sorted(subjects_dir.glob("sub-*")):
        match = re.search(r"(\d+)$", subj_dir.name)
        if not match:
            continue
        sid = int(match.group(1))
        if sid not in pheno.index:
            continue
        stats_dir = subj_dir / "stats"
        required = [stats_dir / name for name in measure_sets]
        if not all(p.is_file() for p in required):
            skipped.append((sid, f"missing required stats for {args.feature_set}"))
            continue
        feats, globals_ = {}, {}
        for path, measures in zip(required, measure_sets.values()):
            f, g = read_fs_stats(path, measures)
            feats.update(f)
            globals_.update(g)
        # FreeSurfer 5.1 (the precomputed ABIDE PCP release) records this as
        # IntraCranialVol / ICV; newer releases use EstimatedTotalIntraCranialVol.
        etiv = (globals_.get("EstimatedTotalIntraCranialVol")
                or globals_.get("IntraCranialVol")
                or globals_.get("ICV"))
        row = pheno.loc[sid]
        try:
            age, sex, dx = float(row.AGE_AT_SCAN), int(row.SEX), int(row.DX_GROUP)
        except (TypeError, ValueError):
            skipped.append((sid, "missing phenotype covariates/diagnosis"))
            continue
        try:
            fd = float(row.get("func_mean_fd", 0.0))
            if not np.isfinite(fd):
                fd = 0.0
        except (TypeError, ValueError):
            fd = 0.0
        if dx not in (1, 2) or not np.isfinite(age) or not etiv or etiv <= 0:
            skipped.append((sid, "invalid diagnosis, age, or eTIV"))
            continue
        records.append({"sub_id": sid, "site": str(row.SITE_ID), "y": int(dx == 1),
                        "age": age, "sex": float(sex == 2), "fd": fd,
                        "etiv": float(etiv), **feats})

    if not records:
        ap.error("no usable subjects found; check SUBJECTS_DIR and FreeSurfer stats files")
    df = pd.DataFrame(records)
    feature_cols = [c for c in df.columns if c not in
                    {"sub_id", "site", "y", "age", "sex", "fd", "etiv"}]
    if args.feature_set == "dong_hbm":
        # Keep the fixed 1,417-feature atlas schema and drop a subject if any
        # requested regional statistic is missing.
        valid = df[feature_cols].notna().all(axis=1)
        df = df.loc[valid].reset_index(drop=True)
    else:
        # Retain only features complete across the dataset, avoiding
        # subject-specific imputation in the legacy feature set.
        feature_cols = [c for c in feature_cols if df[c].notna().all()]
        valid = df[feature_cols].notna().sum(axis=1) >= min_features
        df = df.loc[valid].reset_index(drop=True)
    if len(feature_cols) < min_features or df.empty:
        ap.error(f"only {len(feature_cols)} complete features / {len(df)} usable subjects; "
                 "check recon-all output and lower --min-features only if justified")
    if args.feature_set == "dong_hbm" and len(feature_cols) != 1417:
        ap.error(f"Dong et al. feature schema expected exactly 1417 complete features, found {len(feature_cols)}")
    X = df[feature_cols].to_numpy(dtype=np.float32)
    np.savez_compressed(out_dir / "dataset.npz", X=X, y=df.y.to_numpy(dtype=np.int64),
                        site=df.site.to_numpy(dtype=str), age=df.age.to_numpy(dtype=np.float32),
                        sex=df.sex.to_numpy(dtype=np.float32), fd=df.fd.to_numpy(dtype=np.float32),
                        etiv=df.etiv.to_numpy(dtype=np.float32), sub_id=df.sub_id.to_numpy(dtype=np.int64),
                        feature_names=np.asarray(feature_cols, dtype=str))
    df[["sub_id", "site", "y", "age", "sex", "etiv"]].to_csv(out_dir / "subjects_after_qc.csv", index=False)
    print(f"Saved {X.shape[0]} subjects x {X.shape[1]} T1 features to {out_dir / 'dataset.npz'}")
    print("Group counts (ASD=1, TD=0):", df.y.value_counts().sort_index().to_dict())
    print(f"Feature set: {args.feature_set}")
    print(f"Skipped {len(skipped)} subjects lacking required stats / valid covariates")


if __name__ == "__main__":
    main()
