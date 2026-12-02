"""Train 1D-CNN and graph-convolutional GRU on CC200 ROI time series.

Uses the same matched 989-person fMRI/T1 cohort as the final comparison:
814 non-NYU participants for five-fold site-grouped development and 175 NYU
participants for the separate final test. All settings are fixed in advance;
NYU is not used for model selection.

Usage (the filtered project folder is now the default):
  python codes/train_timeseries_deep_models.py \
    --timeseries-dir ../abide_asd_execution/pcp_download/ABIDE_pcp/cpac/filt_noglobal
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TS = ROOT / "data/timeseries_cc200_989"
OUT = ROOT / "outputs/results/timeseries_deep_models"
MODELS = ROOT / "models"
SEED = 42
N_TIME = 100
EPOCHS = 12
BATCH = 48
torch.set_num_threads(4)


def load_series(ts_dir: Path):
    f = np.load(ROOT / "outputs/data/cc200_fmri/dataset.npz", allow_pickle=True)
    t = np.load(ROOT / "outputs/data/cc200_t1/dataset.npz", allow_pickle=True)
    t1_ids = set(map(int, t["sub_id"]))
    keep = [i for i, sid in enumerate(f["sub_id"]) if int(sid) in t1_ids]
    wanted = [int(f["sub_id"][i]) for i in keep]
    by_id = {}
    for path in ts_dir.glob("*_rois_cc200.1D"):
        m = re.search(r"_(\d+)_rois_cc200\.1D$", path.name)
        if m:
            by_id[int(m.group(1))] = path
    missing = [sid for sid in wanted if sid not in by_id]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} matched CC200 series; examples: {missing[:10]}")
    xs = []
    for sid in wanted:
        raw = np.loadtxt(by_id[sid], comments="#", dtype=np.float32)
        if raw.ndim != 2 or raw.shape[1] != 200:
            raise ValueError(f"Expected time x 200 ROI matrix: {by_id[sid]} has {raw.shape}")
        # Resample each scan to a shared length, then z-score each ROI within scan.
        loc = np.linspace(0, raw.shape[0] - 1, N_TIME)
        left = np.floor(loc).astype(int); right = np.minimum(left + 1, raw.shape[0] - 1)
        w = (loc - left).astype(np.float32)[:, None]
        z = raw[left] * (1 - w) + raw[right] * w
        z = z - z.mean(axis=0, keepdims=True)
        sd = z.std(axis=0, keepdims=True)
        z = z / np.maximum(sd, 1e-5)
        xs.append(z.T.astype(np.float32)) # [ROI, time]
    X = np.stack(xs)
    return X, f["y"][keep].astype(np.int64), f["site"][keep].astype(str), np.asarray(wanted, dtype=np.int64)


class TemporalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(200, 32, kernel_size=7, stride=2, padding=3), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 48, kernel_size=5, stride=2, padding=2), nn.BatchNorm1d(48), nn.GELU(),
            nn.Conv1d(48, 64, kernel_size=3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(.45),
        )
        self.head = nn.Linear(64, 1)
    def forward(self, x):
        return self.head(self.features(x)).squeeze(-1)


class GraphConvGRU(nn.Module):
    def __init__(self, hidden=12, gru_hidden=32):
        super().__init__()
        self.node_mix = nn.Linear(2, hidden)
        self.gru = nn.GRU(hidden * 2, gru_hidden, batch_first=True)
        self.drop = nn.Dropout(.45)
        self.head = nn.Linear(gru_hidden, 1)
    def forward(self, x, adjacency):
        # x: batch x ROI x time. Propagate each signal to neighboring ROIs,
        # embed the self and neighbor signals, pool nodes, then model time.
        xt = x.transpose(1, 2) # batch x time x node
        neigh = torch.einsum("ij,btj->bti", adjacency, xt)
        h = torch.nn.functional.gelu(self.node_mix(torch.stack([xt, neigh], dim=-1)))
        pooled = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=-1)
        _, hidden = self.gru(pooled)
        return self.head(self.drop(hidden[-1])).squeeze(-1)


def train_graph(Xtrain: np.ndarray, topk: int = 10) -> torch.Tensor:
    # Estimate the ROI graph using only the current training partition.
    z = torch.tensor(Xtrain, dtype=torch.float32)
    z = z - z.mean(dim=-1, keepdim=True)
    z = z / z.std(dim=-1, keepdim=True).clamp_min(1e-5)
    z = z / np.sqrt(z.shape[-1] - 1)
    corr = torch.matmul(z, z.transpose(1, 2)).mean(dim=0).abs()
    corr.fill_diagonal_(0)
    indices = corr.topk(topk, dim=1).indices
    A = torch.zeros_like(corr)
    A.scatter_(1, indices, 1.0)
    A = torch.maximum(A, A.T)
    A.fill_diagonal_(1.0)
    degree = A.sum(1).clamp_min(1).rsqrt()
    return degree[:, None] * A * degree[None, :]


def make_model(kind: str):
    return TemporalCNN() if kind == "1d_cnn" else GraphConvGRU()


def logits(model, X, A, device):
    model.eval()
    chunks=[]
    with torch.no_grad():
        for start in range(0, len(X), 96):
            xb=torch.tensor(X[start:start+96],dtype=torch.float32,device=device)
            out=model(xb) if A is None else model(xb, A)
            chunks.append(out.cpu().numpy())
    return np.concatenate(chunks)


def fit(kind: str, X, y, A, seed: int, device: str):
    torch.manual_seed(seed); np.random.seed(seed)
    model=make_model(kind).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=.02)
    lossfn=nn.BCEWithLogitsLoss()
    xt=torch.tensor(X,dtype=torch.float32); yt=torch.tensor(y,dtype=torch.float32)
    Adev=A.to(device) if A is not None else None
    generator=torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        model.train()
        order=torch.randperm(len(xt),generator=generator)
        for start in range(0,len(order),BATCH):
            ix=order[start:start+BATCH]
            xb=xt[ix].to(device); yb=yt[ix].to(device)
            opt.zero_grad(set_to_none=True)
            out=model(xb) if Adev is None else model(xb,Adev)
            loss=lossfn(out,yb); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.0); opt.step()
    return model


def metric(y, s):
    yp=(s>=0).astype(int); tn,fp,fn,tp=confusion_matrix(y,yp,labels=[0,1]).ravel()
    return {"accuracy":float(accuracy_score(y,yp)),"balanced_accuracy":float(balanced_accuracy_score(y,yp)),
            "auc":float(roc_auc_score(y,s)),"sensitivity":float(tp/max(tp+fn,1)),
            "specificity":float(tn/max(tn+fp,1)),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--timeseries-dir",type=Path,default=DEFAULT_TS)
    args=parser.parse_args()
    if not args.timeseries_dir.exists(): raise FileNotFoundError(f"Set --timeseries-dir; not found: {args.timeseries_dir}")
    OUT.mkdir(parents=True,exist_ok=True); MODELS.mkdir(exist_ok=True)
    X,y,site,ids=load_series(args.timeseries_dir)
    nyu=np.flatnonzero(site=="NYU"); dev=np.flatnonzero(site!="NYU")
    if len(dev)!=814 or len(nyu)!=175: raise ValueError(f"Expected matched cohort 814+175, got {len(dev)}+{len(nyu)}")
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    splits=list(splitter.split(np.zeros(len(dev)),y[dev],groups=site[dev]))
    device="cpu" # deterministic compact runs; avoids host-specific GPU issues
    folds=[]; allpred=[]; finalmetrics=[]
    for kind, label in [("1d_cnn","1D-CNN"),("gc_gru","GC-GRU")]:
        print(f"Training {label}; {len(dev)} development, {len(nyu)} NYU test; device={device}",flush=True)
        for fold,(trloc,valoc) in enumerate(splits,1):
            tr=dev[trloc]; va=dev[valoc]
            A=train_graph(X[tr]) if kind=="gc_gru" else None
            model=fit(kind,X[tr],y[tr],A,SEED+fold+(100 if kind=="gc_gru" else 0),device)
            strn=logits(model,X[tr],A,device); sva=logits(model,X[va],A,device)
            folds.append({"model":label,"fold":fold,"n_train":len(tr),"n_validation":len(va),
                          "training_accuracy":metric(y[tr],strn)["accuracy"],
                          "validation_accuracy":metric(y[va],sva)["accuracy"],
                          "validation_balanced_accuracy":metric(y[va],sva)["balanced_accuracy"],
                          "validation_auc":metric(y[va],sva)["auc"],"epochs":EPOCHS})
            print(f"  fold {fold}/5: train={folds[-1]['training_accuracy']:.3f}, val={folds[-1]['validation_accuracy']:.3f}",flush=True)
        A=train_graph(X[dev]) if kind=="gc_gru" else None
        model=fit(kind,X[dev],y[dev],A,SEED+999+(100 if kind=="gc_gru" else 0),device)
        strn=logits(model,X[dev],A,device); stest=logits(model,X[nyu],A,device)
        met=metric(y[nyu],stest)
        finalmetrics.append({"model":label,"n_train":len(dev),"n_test":len(nyu),"final_train_accuracy":metric(y[dev],strn)["accuracy"],**met,"epochs":EPOCHS})
        allpred += [{"model":label,"sub_id":int(ids[i]),"site":site[i],"y_true":int(y[i]),"score":float(s),"y_pred":int(s>=0)} for i,s in zip(nyu,stest)]
        ckpt={"model":label,"state_dict":model.cpu().state_dict(),"epochs":EPOCHS,"n_time":N_TIME,
              "n_rois":200,"normalization":"within-scan ROI z-score after linear resampling to 100 time points",
              "graph_topk":10 if A is not None else None,"adjacency":A.cpu() if A is not None else None}
        torch.save(ckpt,MODELS/("timeseries_"+kind+".pt"))
    pd.DataFrame(folds).to_csv(OUT/"outer_fold_metrics.csv",index=False)
    pd.DataFrame(finalmetrics).to_csv(OUT/"nyu_test_metrics.csv",index=False)
    pd.DataFrame(allpred).to_csv(OUT/"nyu_test_predictions.csv",index=False)
    summary=[]
    fd=pd.DataFrame(folds)
    for m,g in fd.groupby("model",sort=False):
        q=next(x for x in finalmetrics if x["model"]==m)
        summary.append({"model":m,"cv_training_accuracy_mean":g.training_accuracy.mean(),
                        "cv_validation_accuracy_mean":g.validation_accuracy.mean(),
                        "cv_validation_accuracy_sd":g.validation_accuracy.std(ddof=1),
                        "cv_validation_auc_mean":g.validation_auc.mean(),"nyu_test_accuracy":q["accuracy"],
                        "nyu_test_balanced_accuracy":q["balanced_accuracy"],"nyu_test_auc":q["auc"],
                        "final_refit_training_accuracy":q["final_train_accuracy"],"epochs":EPOCHS})
    pd.DataFrame(summary).to_csv(OUT/"model_summary.csv",index=False)
    meta={"cohort":"Matched ABIDE I CC200 fMRI/T1 cohort","n_total":len(y),"n_development":len(dev),"n_nyu_test":len(nyu),
          "development_sites":int(len(set(site[dev]))),"cv":"Five-fold StratifiedGroupKFold; acquisition site groups kept intact.",
          "models":"Small temporal 1D-CNN and graph-convolutional GRU trained separately; same time-series input and split.",
          "input":"CPAC filtered no-global CC200 ROI time series, standardized per ROI within subject and linearly resampled to 100 points.",
          "graph":"GC-GRU adjacency is the symmetrized top-10 mean absolute ROI correlation graph calculated using only each fold's training participants; final graph fit on all 814 development participants.",
          "training":"Fixed 12 epochs, AdamW learning rate 0.0008, weight decay 0.02, dropout 0.45; settings fixed before NYU evaluation.",
          "interpretation":"NYU is held out in this run, though used in earlier project experiments. Deep model results are exploratory and should be reported with site-grouped validation."}
    (OUT/"protocol.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("\nNYU TEST RESULTS",flush=True)
    print(pd.DataFrame(finalmetrics).to_string(index=False,float_format=lambda v:f"{v:.3f}"),flush=True)


if __name__=="__main__": main()
