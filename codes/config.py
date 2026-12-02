"""Shared paths for the clean ABIDE project layout."""
import os
from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
SEARCH_ROOTS = [Path(p) for p in os.environ.get("ABIDE_ROOTS", "").split(":") if p] + [PROJECT_DIR, PROJECT_DIR.parent]
def _walk_find(match, want_dir, maxdepth=4):
    for root in SEARCH_ROOTS:
        if not root.exists(): continue
        base=len(root.parts)
        for dp,dns,fns in os.walk(root):
            if len(Path(dp).parts)-base >= maxdepth: dns[:]=[]
            for n in (dns if want_dir else fns):
                if match(n): return Path(dp)/n
    return None
PHENO_NAME="phenotypic.csv"
PHENO_CSV=Path(os.environ.get("ABIDE_PHENO", DATA_DIR/PHENO_NAME))
RAW_DIR=Path(os.environ.get("ABIDE_RAW", "/mnt/e/project/asd/1/ABIDE"))
PCP_DIR=DATA_DIR/"pcp_download"
ATLAS=os.environ.get("ABIDE_ATLAS","cc200")
PIPELINE="cpac"
BAND_PASS=True
GSR=False
OUT_DIR=Path(os.environ.get("ABIDE_OUT", PROJECT_DIR/"outputs/data/cc200_fmri"))
TS_DIR=Path(os.environ.get("ABIDE_TS", DATA_DIR/"timeseries"))
PLOT_DIR=OUT_DIR/"plots"
for _d in (OUT_DIR,TS_DIR,PLOT_DIR): _d.mkdir(parents=True,exist_ok=True)
MAX_MEAN_FD=float(os.environ.get("ABIDE_MAX_FD",0.5))
MIN_VOLUMES=70
