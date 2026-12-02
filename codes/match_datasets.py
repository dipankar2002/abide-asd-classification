"""Create two dataset files restricted to subjects shared by two feature datasets."""
import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--left", required=True, help="first dataset.npz")
    ap.add_argument("--right", required=True, help="second dataset.npz")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fd-source", choices=("strict", "left", "right"), default="strict",
                    help="on mismatched FD values, use this dataset as the shared FD covariate")
    args = ap.parse_args()
    left, right = np.load(args.left, allow_pickle=True), np.load(args.right, allow_pickle=True)
    li = {int(s): i for i, s in enumerate(left["sub_id"])}
    ri = {int(s): i for i, s in enumerate(right["sub_id"])}
    ids = sorted(li.keys() & ri.keys())
    if not ids:
        ap.error("no shared subject IDs")
    ix_l = np.asarray([li[s] for s in ids])
    ix_r = np.asarray([ri[s] for s in ids])
    for key in ("y", "site", "age", "sex", "fd"):
        if key in left.files and key in right.files:
            a, b = left[key][ix_l], right[key][ix_r]
            equal = np.array_equal(a.astype(str), b.astype(str)) if key in ("y", "site") else np.allclose(a, b)
            if not equal and not (key == "fd" and args.fd_source != "strict"):
                ap.error(f"{key} differs between datasets on shared IDs")
    common = {"sub_id": np.asarray(ids, dtype=np.int64)}
    for key in ("y", "site", "age", "sex", "fd"):
        if key in left.files:
            common[key] = left[key][ix_l]
        elif key in right.files:
            common[key] = right[key][ix_r]
    if args.fd_source == "right" and "fd" in right.files:
        common["fd"] = right["fd"][ix_r]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "left_matched.npz", X=left["X"][ix_l], **common)
    np.savez_compressed(out / "right_matched.npz", X=right["X"][ix_r], **common)
    print(f"Matched {len(ids)} participants; wrote left_matched.npz and right_matched.npz to {out}")


if __name__ == "__main__":
    main()
