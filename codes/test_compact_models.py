"""Freeze compact RBF-SVM and GCN settings using non-NYU sites, test NYU once."""
import json,importlib
from pathlib import Path
import numpy as np,pandas as pd,torch,torch.nn as nn
from sklearn.feature_selection import SelectKBest,f_classif
from sklearn.metrics import accuracy_score,balanced_accuracy_score,roc_auc_score,confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/results/overfit_reduction'
f=np.load(ROOT/'outputs/data/cc200_fmri/dataset.npz',allow_pickle=True);t=np.load(ROOT/'outputs/data/cc200_t1/dataset.npz',allow_pickle=True)
ti={int(s):i for i,s in enumerate(t['sub_id'])};pairs=[(i,ti[int(s)]) for i,s in enumerate(f['sub_id']) if int(s) in ti];fi,tj=np.asarray(pairs).T
for key in ('y','site'):
 if not np.array_equal(f[key][fi].astype(str),t[key][tj].astype(str)):raise RuntimeError(key+' mismatch')
Xf=np.tanh(f['X'][fi]).astype('float32');Xt=t['X'][tj].astype('float32');y=f['y'][fi].astype(int);site=f['site'][fi].astype(str);ids=f['sub_id'][fi].astype(int)
dev=np.flatnonzero(site!='NYU');nyu=np.flatnonzero(site=='NYU')
SEED=143

def metric(yv,s):
 p=np.asarray(s)>=0;tn,fp,fn,tp=confusion_matrix(yv,p,labels=[0,1]).ravel()
 return {'accuracy':float(accuracy_score(yv,p)),'balanced_accuracy':float(balanced_accuracy_score(yv,p)),
  'auc':float(roc_auc_score(yv,s)),'sensitivity':float(tp/max(tp+fn,1)),
  'specificity':float(tn/max(tn+fp,1)),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

# RBF-SVM: select k and C by site-grouped CV on development participants only.
svm_cfg=[(k,c) for k in (250,1000) for c in (.001,.01,.1)]
cv=StratifiedGroupKFold(5,shuffle=True,random_state=SEED)
svm_scores=[]
for k,c in svm_cfg:
 fold_auc=[]
 for tr,va in cv.split(Xf[dev],y[dev],groups=site[dev]):
  model=make_pipeline(StandardScaler(),SelectKBest(f_classif,k=k),SVC(C=c,kernel='rbf',gamma='scale',class_weight='balanced'))
  model.fit(Xf[dev][tr],y[dev][tr]);fold_auc.append(roc_auc_score(y[dev][va],model.decision_function(Xf[dev][va])))
 svm_scores.append((float(np.mean(fold_auc)),k,c))
_,k,c=max(svm_scores,key=lambda z:z[0])
svm=make_pipeline(StandardScaler(),SelectKBest(f_classif,k=k),SVC(C=c,kernel='rbf',gamma='scale',class_weight='balanced'))
svm.fit(Xf[dev],y[dev]);ss=svm.decision_function(Xf[nyu]);sm=metric(y[nyu],ss)

# GCN: choose its compact feature/network config by development-only site CV.
gcn=importlib.import_module('population_gcn');torch.set_num_threads(2);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
configs=[{'kf':500,'kt':100,'hidden':8,'dropout':.75,'weight_decay':.1,'epochs':5},
 {'kf':500,'kt':100,'hidden':16,'dropout':.8,'weight_decay':.2,'epochs':8},
 {'kf':1000,'kt':200,'hidden':8,'dropout':.8,'weight_decay':.2,'epochs':8},
 {'kf':1000,'kt':200,'hidden':16,'dropout':.75,'weight_decay':.1,'epochs':5}]
cv3=StratifiedGroupKFold(3,shuffle=True,random_state=SEED+900)
def gcn_scores(tr,ev,cfg,seed):
 ztr=[];zev=[]
 for X,k in ((Xf,cfg['kf']),(Xt,cfg['kt'])):
  sc=StandardScaler().fit(X[tr]);allz=sc.transform(X)
  sel=SelectKBest(f_classif,k=k).fit(sc.transform(X[tr]),y[tr])
  ztr.append(sel.transform(allz[tr]));zev.append(sel.transform(allz[ev]))
 xtr=np.concatenate(ztr,axis=1).astype('float32');xe=np.concatenate(zev,axis=1).astype('float32')
 idx=np.r_[tr,ev];x=np.concatenate([xtr,xe]).astype('float32')
 adj=gcn.make_graph(site[idx],device);xt=torch.tensor(x,dtype=torch.float32,device=device);yt=torch.tensor(y[tr],dtype=torch.long,device=device)
 torch.manual_seed(seed);model=gcn.PopulationGCN(x.shape[1],hidden=cfg['hidden'],dropout=cfg['dropout']).to(device)
 opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=cfg['weight_decay']);lossf=nn.CrossEntropyLoss()
 for _ in range(cfg['epochs']):
  model.train();opt.zero_grad(set_to_none=True);logits=model(xt,adj)[:len(tr)];loss=lossf(logits,yt);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.5);opt.step()
 model.eval()
 with torch.no_grad():logits=model(xt,adj);s=(logits[:,1]-logits[:,0]).detach().cpu().numpy()
 return s[:len(tr)],s[len(tr):]
config_auc=[]
for ci,cfg in enumerate(configs):
 auc=[]
 for j,(tr,va) in enumerate(cv3.split(Xf[dev],y[dev],groups=site[dev])):
  tr,va=dev[tr],dev[va];_,s=gcn_scores(tr,va,cfg,SEED+ci*10+j);auc.append(roc_auc_score(y[va],s))
 config_auc.append((float(np.mean(auc)),cfg))
_,gc=max(config_auc,key=lambda z:z[0])
_,gs=gcn_scores(dev,nyu,gc,SEED+7000);gm=metric(y[nyu],gs)

rows=[{'model':'Compact fMRI RBF-SVM','development_n':len(dev),'nyu_test_n':len(nyu),'selected_parameters':json.dumps({'k':k,'C':c}),**sm},
 {'model':'Compact fMRI+T1 Population GCN','development_n':len(dev),'nyu_test_n':len(nyu),'selected_parameters':json.dumps(gc),**gm}]
pd.DataFrame(rows).to_csv(OUT/'compact_models_nyu_test.csv',index=False)
allpred=[]
for model,scores in [('Compact fMRI RBF-SVM',ss),('Compact fMRI+T1 Population GCN',gs)]:
 allpred.extend({'model':model,'sub_id':int(ids[i]),'site':site[i],'y_true':int(y[i]),'score':float(s),'y_pred':int(s>=0)} for i,s in zip(nyu,scores))
pd.DataFrame(allpred).to_csv(OUT/'compact_models_nyu_predictions.csv',index=False)
(OUT/'compact_models_nyu_protocol.json').write_text(json.dumps({'development_n':int(len(dev)),'nyu_test_n':int(len(nyu)),'nyu_TD':int((y[nyu]==0).sum()),'nyu_ASD':int((y[nyu]==1).sum()),'selection':'RBF parameters selected by five-fold site-grouped CV on non-NYU participants; GCN config selected by three-fold site-grouped CV on non-NYU participants.','nyu':'NYU excluded from parameter selection and used only for this final scoring. NYU has appeared in earlier project analyses.','linear_svm':'Excluded from this test as requested.','selected_svm':{'k':k,'C':c,'inner_mean_auc':max(svm_scores)[0]},'selected_gcn':gc,'gcn_inner_mean_auc':max(config_auc,key=lambda z:z[0])[0]},indent=2)+'\n')
print(pd.DataFrame(rows).to_string(index=False),flush=True)
