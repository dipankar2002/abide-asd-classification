"""Match rs-fMRI and FreeSurfer T1 features by subject ID and concatenate them."""
import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rest", default="outputs/data/cc200_fmri/dataset.npz", help="resting-state dataset.npz")
    ap.add_argument("--t1", default="outputs/data/cc200_t1/dataset.npz", help="FreeSurfer T1 dataset.npz")
    ap.add_argument("--out-dir", default="outputs/data/cc200_fusion")
    args = ap.parse_args()
    rest = np.load(args.rest, allow_pickle=True)
    t1 = np.load(args.t1, allow_pickle=True)
    r_ids, t_ids = rest["sub_id"], t1["sub_id"]
    t_index = {int(sid): i for i, sid in enumerate(t_ids)}
    pairs = [(i, t_index[int(sid)]) for i, sid in enumerate(r_ids) if int(sid) in t_index]
    if not pairs:
        ap.error("no shared subjects; confirm both datasets use ABIDE I SUB_ID values")
    ri, ti = np.asarray(pairs).T
    for key in ("y", "site"):
        if not np.array_equal(rest[key][ri].astype(str), t1[key][ti].astype(str)):
            ap.error(f"rest/T1 {key} values disagree for matched subject IDs")
    # Keep each modality intact in the same ordered subject table. Feature
    # selection and scaling are subsequently fitted only inside training folds.
    X = np.concatenate([rest["X"][ri], t1["X"][ti]], axis=1).astype(np.float32)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    common = dict(y=rest["y"][ri], site=rest["site"][ri], age=t1["age"][ti],
                  sex=t1["sex"][ti], sub_id=r_ids[ri])
    np.savez_compressed(out / "dataset_rest_matched.npz", X=rest["X"][ri], fd=rest["fd"][ri], **common)
    np.savez_compressed(out / "dataset_t1_matched.npz", X=t1["X"][ti], fd=rest["fd"][ri],
                        etiv=t1["etiv"][ti], **common)
    np.savez_compressed(out / "dataset.npz", X=X, y=rest["y"][ri], site=rest["site"][ri],
                        age=t1["age"][ti], sex=t1["sex"][ti], fd=rest["fd"][ri],
                        etiv=t1["etiv"][ti], sub_id=r_ids[ri], n_rest_features=rest["X"].shape[1],
                        n_t1_features=t1["X"].shape[1])
    print(f"Saved {len(ri)} matched subjects ({rest['X'].shape[1]} rest + "
          f"{t1['X'].shape[1]} T1 features) to {out / 'dataset.npz'}")


if __name__ == "__main__":
    main()
