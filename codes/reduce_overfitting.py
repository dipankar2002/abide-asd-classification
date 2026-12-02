"""Training-only regularization sweep for the three leading model families.

No NYU data are loaded or scored. Model settings are chosen in inner
site-grouped CV and assessed in outer site-grouped CV on non-NYU participants.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/results/overfit_reduction'
OUT.mkdir(exist_ok=True)
SEED=143

f=np.load(ROOT/'outputs/data/cc200_fmri/dataset.npz',allow_pickle=True)
t=np.load(ROOT/'outputs/data/cc200_t1/dataset.npz',allow_pickle=True)
ti={int(s):i for i,s in enumerate(t['sub_id'])}
pairs=[(i,ti[int(s)]) for i,s in enumerate(f['sub_id']) if int(s) in ti]
fi,tj=np.asarray(pairs).T
for key in ('y','site'):
    if not np.array_equal(f[key][fi].astype(str),t[key][tj].astype(str)):
        raise RuntimeError(f'Matched modality {key} mismatch')
Xf=np.tanh(f['X'][fi]).astype('float32')
Xt=t['X'][tj].astype('float32')
y=f['y'][fi].astype(int)
site=f['site'][fi].astype(str)
# Entirely omit NYU from model fitting, tuning, and CV.
dev=np.flatnonzero(site!='NYU')
Xf,y,site=Xf[dev],y[dev],site[dev]
Xt=Xt[dev]

OUTER=StratifiedGroupKFold(5,shuffle=True,random_state=SEED)
SVM_CFG={
 'fMRI RBF-SVM':[(k,c) for k in (250,1000) for c in (0.001,0.01,0.1)],
 'fMRI linear SVM':[(k,c) for k in (250,1000) for c in (1e-5,1e-4,1e-3)],
}

def svm_fit_score(Xtr,ytr,Xev,cfg,kind):
    k,c=cfg
    clf=(SVC(C=c,kernel='rbf',gamma='scale',class_weight='balanced') if kind=='rbf' else
         LinearSVC(C=c,class_weight='balanced',dual='auto',max_iter=20000,random_state=SEED))
    model=make_pipeline(StandardScaler(),SelectKBest(f_classif,k=k),clf)
    model.fit(Xtr,ytr)
    return model.decision_function(Xtr),model.decision_function(Xev)

def metrics(yv,s):
    p=np.asarray(s)>=0
    return {'accuracy':float(accuracy_score(yv,p)),
            'balanced_accuracy':float(balanced_accuracy_score(yv,p)),
            'auc':float(roc_auc_score(yv,s))}

fold_rows=[]
for kind,name in [('rbf','fMRI RBF-SVM'),('linear','fMRI linear SVM')]:
    print('\n'+name,flush=True)
    for fold,(tr,va) in enumerate(OUTER.split(Xf,y,groups=site),1):
        inner=StratifiedGroupKFold(2,shuffle=True,random_state=SEED+fold)
        splits=list(inner.split(Xf[tr],y[tr],groups=site[tr]))
        options=[]
        for k,c in SVM_CFG[name]:
            auc=[]
            for a,b in splits:
                _,s=svm_fit_score(Xf[tr][a],y[tr][a],Xf[tr][b],(k,c),kind)
                auc.append(roc_auc_score(y[tr][b],s))
            options.append((float(np.mean(auc)),(k,c)))
        inner_auc,cfg=max(options,key=lambda z:z[0])
        st,sv=svm_fit_score(Xf[tr],y[tr],Xf[va],cfg,kind)
        mt,mv=metrics(y[tr],st),metrics(y[va],sv)
        fold_rows.append({'model':name,'fold':fold,'train_accuracy':mt['accuracy'],
          'validation_accuracy':mv['accuracy'],'validation_balanced_accuracy':mv['balanced_accuracy'],
          'validation_auc':mv['auc'],'train_validation_gap':mt['accuracy']-mv['accuracy'],
          'selected_k':cfg[0],'selected_C':cfg[1],'inner_auc':inner_auc})
        print(f' fold {fold}: train={mt["accuracy"]:.3f} val={mv["accuracy"]:.3f} k={cfg[0]} C={cfg[1]}',flush=True)
        pd.DataFrame(fold_rows).to_csv(OUT/'fold_metrics_progress.csv',index=False)

# Population GCN fusion: smaller feature sets/network, higher dropout/decay,
# fewer epochs. Each candidate is picked from inner held-site validation AUC.
import importlib
gcn=importlib.import_module('population_gcn')
torch.set_num_threads(2)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
GCN_CFG=[
 {'kf':500,'kt':100,'hidden':8,'dropout':.75,'weight_decay':.1,'epochs':5},
 {'kf':500,'kt':100,'hidden':16,'dropout':.8,'weight_decay':.2,'epochs':8},
 {'kf':1000,'kt':200,'hidden':8,'dropout':.8,'weight_decay':.2,'epochs':8},
 {'kf':1000,'kt':200,'hidden':16,'dropout':.75,'weight_decay':.1,'epochs':5},
]

def fit_gcn(tr,ev,cfg,seed):
    # Feature selection and scaling are fitted on tr only.
    blocks=[]
    for X,k in ((Xf,cfg['kf']),(Xt,cfg['kt'])):
        sc=StandardScaler().fit(X[tr]); ztr=sc.transform(X[tr]); zall=sc.transform(X)
        sel=SelectKBest(f_classif,k=k).fit(ztr,y[tr])
        blocks += [sel.transform(ztr),sel.transform(zall)]
    xtr=np.concatenate((blocks[0],blocks[2]),axis=1).astype('float32')
    xall=np.concatenate((blocks[1],blocks[3]),axis=1).astype('float32')
    # Node order is train then evaluation so labels align with training nodes.
    idx=np.r_[tr,ev]
    adj=gcn.make_graph(site[idx],device)
    xx=torch.tensor(xall[idx],dtype=torch.float32,device=device)
    yy=torch.tensor(y[tr],dtype=torch.long,device=device)
    model=gcn.PopulationGCN(xtr.shape[1],hidden=cfg['hidden'],dropout=cfg['dropout']).to(device)
    torch.manual_seed(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=cfg['weight_decay'])
    lossfn=nn.CrossEntropyLoss()
    for _ in range(cfg['epochs']):
        model.train();opt.zero_grad(set_to_none=True)
        logits=model(xx,adj)[:len(tr)]
        loss=lossfn(logits,yy);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.5);opt.step()
    model.eval()
    with torch.no_grad():
        logits=model(xx,adj);score=(logits[:,1]-logits[:,0]).detach().cpu().numpy()
    return score[:len(tr)],score[len(tr):]

print('\nPopulation GCN fMRI+T1',flush=True)
for fold,(tr,va) in enumerate(OUTER.split(Xf,y,groups=site),1):
    inner=StratifiedGroupKFold(2,shuffle=True,random_state=SEED+100+fold)
    splits=list(inner.split(Xf[tr],y[tr],groups=site[tr]))
    opts=[]
    for ci,cfg in enumerate(GCN_CFG):
        auc=[]
        for j,(a,b) in enumerate(splits):
            itr,iva=tr[a],tr[b]
            _,s=fit_gcn(itr,iva,cfg,SEED+fold*100+ci*10+j)
            auc.append(roc_auc_score(y[iva],s))
        opts.append((float(np.mean(auc)),cfg))
    inner_auc,cfg=max(opts,key=lambda z:z[0])
    st,sv=fit_gcn(tr,va,cfg,SEED+1000+fold)
    mt,mv=metrics(y[tr],st),metrics(y[va],sv)
    fold_rows.append({'model':'Population GCN fMRI+T1','fold':fold,'train_accuracy':mt['accuracy'],
      'validation_accuracy':mv['accuracy'],'validation_balanced_accuracy':mv['balanced_accuracy'],
      'validation_auc':mv['auc'],'train_validation_gap':mt['accuracy']-mv['accuracy'],
      'selected_k':f"{cfg['kf']}+{cfg['kt']}",'selected_C':'','inner_auc':inner_auc,
      'selected_config':json.dumps(cfg)})
    print(f' fold {fold}: train={mt["accuracy"]:.3f} val={mv["accuracy"]:.3f} cfg={cfg}',flush=True)
    pd.DataFrame(fold_rows).to_csv(OUT/'fold_metrics_progress.csv',index=False)

fold=pd.DataFrame(fold_rows)
fold.to_csv(OUT/'fold_metrics.csv',index=False)
summary=fold.groupby('model',sort=False).agg(
 training_accuracy_mean=('train_accuracy','mean'),
 validation_accuracy_mean=('validation_accuracy','mean'),
 validation_accuracy_sd=('validation_accuracy','std'),
 validation_balanced_accuracy_mean=('validation_balanced_accuracy','mean'),
 validation_auc_mean=('validation_auc','mean'),
 train_validation_gap_mean=('train_validation_gap','mean'),
 selected_parameters=('selected_k',lambda s:json.dumps(list(s)))).reset_index()
summary.to_csv(OUT/'model_summary.csv',index=False)
(OUT/'protocol.json').write_text(json.dumps({
 'development_n':int(len(y)),'nyu_used':False,
 'outer_cv':'Five-fold StratifiedGroupKFold, entire sites held out.',
 'inner_cv':'Two-fold StratifiedGroupKFold within each outer training fold selects settings by mean AUC.',
 'target':'Reduce training-validation gap while monitoring site validation; NYU excluded entirely.',
 'svm_search':{k:[{'k':a,'C':b} for a,b in v] for k,v in SVM_CFG.items()},
 'gcn_configs':GCN_CFG,
 'limitation':'Validation is outer-fold estimate; no independent final test evaluated in this run.'},indent=2)+'\n')
print('\nSUMMARY\n'+summary.to_string(index=False,float_format=lambda z:f'{z:.3f}'),flush=True)
