"""Run this first:  python check_setup.py   -> tells you what is found / missing."""
import importlib, re, shutil, sys, urllib.request, urllib.error
import pandas as pd
from config import *

def ok(m): print("  [ok]", m)
def bad(m): print("  [!!]", m)

print(f"Project folder : {PROJECT_DIR}\nPython         : {sys.version.split()[0]}")
print("\nPackages")
for mod, pip in [("numpy","numpy"),("pandas","pandas"),("scipy","scipy"),("sklearn","scikit-learn"),
                 ("nilearn","nilearn"),("nibabel","nibabel"),("matplotlib","matplotlib"),("joblib","joblib"),("torch","torch")]:
    try:
        m = importlib.import_module(mod); ok(f"{mod} {getattr(m, '__version__', '')}")
        if mod == "torch":
            (ok if m.cuda.is_available() else bad)(f"GPU available: {m.cuda.is_available()}"
                + (f" ({m.cuda.get_device_name(0)})" if m.cuda.is_available() else " (DL will run on CPU, slow)"))
    except Exception:
        bad(f"{mod} missing -> pip install {pip}")

print("\nPhenotype CSV")
need = ["SUB_ID","SITE_ID","DX_GROUP","AGE_AT_SCAN","SEX","FILE_ID","func_mean_fd"]
if PHENO_CSV.exists():
    ok(str(PHENO_CSV)); df = pd.read_csv(PHENO_CSV)
    miss = [c for c in need if c not in df.columns]
    (bad if miss else ok)(f"{len(df)} rows; " + (f"missing columns {miss} (use the *_preprocessed1.csv file)" if miss else "all needed columns present"))
    if not miss:
        has = df[df.FILE_ID != "no_filename"]
        ok(f"{len(has)} subjects have PCP files (ASD {int((has.DX_GROUP==1).sum())} / TD {int((has.DX_GROUP==2).sum())})")
else:
    bad(f"not found: {PHENO_CSV}\n       copy {PHENO_NAME} into {PROJECT_DIR / "data"} (or set ABIDE_PHENO)")
    df = None

print("\nRaw scans (only needed for the optional T1 arm)")
if RAW_DIR.exists():
    subs = [p for p in RAW_DIR.iterdir() if p.is_dir() and re.search(r"_(\d{5,7})$", p.name)]
    both = sum(1 for p in subs if any(p.rglob("mprage.nii.gz")) and any(p.rglob("rest.nii.gz")))
    ok(f"{RAW_DIR}: {len(subs)} subject folders, {both} with both mprage + rest")
    if df is not None and "SUB_ID" in df:
        ids = {int(re.search(r"_(\d+)$", p.name).group(1)) for p in subs}
        ok(f"{len(ids & set(df.SUB_ID))} of {len(df)} phenotype subjects found in raw folder")
else:
    bad(f"raw folder not found: {RAW_DIR} (fine to ignore for the main pipeline)")

print("\nDisk / network")
free = shutil.disk_usage(PROJECT_DIR).free / 1e9
(ok if free > 5 else bad)(f"{free:.0f} GB free where the project lives")
if str(PROJECT_DIR).startswith("/mnt/"):
    print("  [i ] project is on a Windows drive (/mnt/...): fine, but I/O is slower than the Linux home folder")
url = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Outputs/cpac/filt_noglobal/rois_cc200/Pitt_0050003_rois_cc200.1D"
try:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=15) as r:
        ok(f"PCP S3 reachable (HTTP {r.status})")
except urllib.error.HTTPError as e:
    bad(f"S3 answered HTTP {e.code}. Open this URL in a browser to test: {url}\n       (403/404 here can mean a blocked network OR a wrong file name; a successful download starts a text file)")
except Exception as e:
    bad(f"cannot reach PCP S3 ({e}) -> check internet/proxy")
