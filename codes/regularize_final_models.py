"""Reduce overfitting in top RFE-SVM and fusion-GCN models.

All model/regularization choices use only non-NYU site-grouped folds. NYU is
scored after settings are selected. SVM C and GCN capacity/dropout/decay/epochs
are searched inside each outer training fold.
"""
import importlib,json,joblib
from pathlib import Path
import numpy as np,pandas as pd,torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFE
from sklearn.linear_model import RidgeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,balanced_accuracy_score,roc_auc_score,confusion_matrix

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/results/regularization';OUT.mkdir(exist_ok=True);MODEL_DIR=ROOT/'models';MODEL_DIR.mkdir(exist_ok=True)
SEED=42;DEV=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(4)
gcn=importlib.import_module('population_gcn')
f=np.load(ROOT/'outputs/data/cc200_fmri/dataset.npz',allow_pickle=True);t=np.load(ROOT/'outputs/data/cc200_t1/dataset.npz',allow_pickle=True)
ti={int(s):i for i,s in enumerate(t['sub_id'])};pairs=[(i,ti[int(s)]) for i,s in enumerate(f['sub_id']) if int(s) in ti];fi,tj=np.asarray(pairs).T
for k in ('y','site'):
 if not np.array_equal(f[k][fi].astype(str),t[k][tj].astype(str)):raise ValueError(k+' mismatch')
Xf=np.tanh(f['X'][fi]).astype('float32');Xt=t['X'][tj].astype('float32');y=f['y'][fi].astype(int);site=f['site'][fi].astype(str);ids=f['sub_id'][fi].astype(int)
dev=np.flatnonzero(site!='NYU');nyu=np.flatnonzero(site=='NYU')
outer=list(StratifiedGroupKFold(5,shuffle=True,random_state=SEED).split(np.zeros(len(dev)),y[dev],groups=site[dev]))

def metrics(yv,s):
 p=np.asarray(s)>=0;tn,fp,fn,tp=confusion_matrix(yv,p,labels=[0,1]).ravel()
 return {'accuracy':float(accuracy_score(yv,p)),'balanced_accuracy':float(balanced_accuracy_score(yv,p)),'auc':float(roc_auc_score(yv,s)),'sensitivity':float(tp/max(tp+fn,1)),'specificity':float(tn/max(tn+fp,1)),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

def make_svm_features(tr,modality):
 blocks=[];cards=[]
 for name,X,k in [('fmri',Xf,4000),('t1',Xt,800)]:
  if modality not in (name,'fusion'):continue
  print(f'  ranking {name} features: {k}',flush=True)
  sc=StandardScaler().fit(X[tr]);z=sc.transform(X[tr]);selector=RFE(RidgeClassifier(solver='lsqr'),n_features_to_select=k,step=.5).fit(z,y[tr])
  blocks.append((selector.transform(z),selector.transform(sc.transform(X))));cards.append((name,sc,selector))
 return np.concatenate([a for a,b in blocks],axis=1),np.concatenate([b for a,b in blocks],axis=1),cards
def fit_svm_scores(ztr,ytr,zeval,C):
 model=SVC(C=C,kernel='rbf',gamma='scale').fit(ztr,ytr)
 return model.decision_function(ztr),model.decision_function(zeval),model

def make_gcn_features(tr,eval_idx,kf=4000,kt=800):
 xtr,xall,_=gcn.select_features(Xf,Xt,y,tr,'fusion',kf,kt)
 return xtr,xall[eval_idx]
def fit_gcn(xtr,ytr,str_,xev,sev,cfg,seed):
 torch.manual_seed(seed);A=gcn.make_graph(str_,DEV);Ae=gcn.make_graph(sev,DEV)
 xt=torch.tensor(xtr,dtype=torch.float32,device=DEV);yt=torch.tensor(ytr,dtype=torch.long,device=DEV);xe=torch.tensor(xev,dtype=torch.float32,device=DEV)
 model=gcn.PopulationGCN(xtr.shape[1],hidden=cfg['hidden'],dropout=cfg['dropout']).to(DEV)
 opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=cfg['weight_decay']);lossfn=nn.CrossEntropyLoss()
 for ep in range(cfg['epochs']):
  print(f'  GCN epoch {ep+1}/{cfg["epochs"]}',flush=True)
  model.train();opt.zero_grad(set_to_none=True);loss=lossfn(model(xt,A),yt);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.5);opt.step()
 model.eval()
 with torch.no_grad():a=model(xt,A);b=model(xe,Ae)
 return (a[:,1]-a[:,0]).cpu().numpy(),(b[:,1]-b[:,0]).cpu().numpy(),model

# Compact, stronger regularization search. SVM feature counts remain those of
# the established RFE model; C is reduced. GCN tests smaller hidden layers,
# higher dropout/decay, fewer epochs, and a reduced feature set.
C_GRID=[.001,.01,.1,1.0]
GCN_GRID=[{'kf':2000,'kt':400,'hidden':16,'dropout':.70,'weight_decay':.05,'epochs':6},
          {'kf':2000,'kt':400,'hidden':32,'dropout':.70,'weight_decay':.10,'epochs':8},
          {'kf':4000,'kt':800,'hidden':32,'dropout':.65,'weight_decay':.05,'epochs':8}]
SVM_NAMES={'RFE-RBF-SVM fMRI':'fmri','RFE-RBF-SVM fMRI+T1':'fusion'}
fold_rows=[];final_rows=[];predrows=[]

for name,modality in SVM_NAMES.items():
 print('\n'+name,flush=True)
 for fold,(trloc,valoc) in enumerate(outer,1):
  tr,va=dev[trloc],dev[valoc];inner_fit,inner_stop=gcn.stratified_site_validation(site,y,tr,SEED+fold)
  zfit,zall,cards=make_svm_features(inner_fit,modality);zstop=zall[inner_stop]
  inner_auc=[]
  for C in C_GRID:
   _,s,_=fit_svm_scores(zfit,y[inner_fit],zstop,C);inner_auc.append(roc_auc_score(y[inner_stop],s))
  C=C_GRID[int(np.argmax(inner_auc))]
  ztr,zall,cards_outer=make_svm_features(tr,modality);st,sv,model=fit_svm_scores(ztr,y[tr],zall[va],C);mt,mv=metrics(y[tr],st),metrics(y[va],sv)
  fold_rows.append({'model':name,'fold':fold,'n_train':len(tr),'n_validation':len(va),'training_accuracy':mt['accuracy'],'validation_accuracy':mv['accuracy'],'validation_balanced_accuracy':mv['balanced_accuracy'],'validation_auc':mv['auc'],'selected_C':C,'inner_auc_by_C':json.dumps(dict(zip(C_GRID,inner_auc)))})
  pd.DataFrame(fold_rows).to_csv(OUT/'outer_fold_metrics_progress.csv',index=False)
  print(f' fold {fold}: train={mt["accuracy"]:.3f}, val={mv["accuracy"]:.3f}, C={C}',flush=True)
 # Final C is selected only by a development-site inner split.
 inner_fit,inner_stop=gcn.stratified_site_validation(site,y,dev,9000);zfit,zall,_=make_svm_features(inner_fit,modality);auc=[]
 for C in C_GRID:
  _,s,_=fit_svm_scores(zfit,y[inner_fit],zall[inner_stop],C);auc.append(roc_auc_score(y[inner_stop],s))
 C=C_GRID[int(np.argmax(auc))];ztr,zall,cards=make_svm_features(dev,modality);st,snyu,model=fit_svm_scores(ztr,y[dev],zall[nyu],C);joblib.dump({'model':model,'feature_transformers':cards,'C':C,'modality':modality},MODEL_DIR/(name.replace(' ','_')+'.joblib'),compress=3)
 mm=metrics(y[nyu],snyu);final_rows.append({'model':name,'selected_C':C,**mm})
 predrows.extend({'model':name,'sub_id':int(ids[i]),'y_true':int(y[i]),'site':site[i],'score':float(s),'y_pred':int(s>=0)} for i,s in zip(nyu,snyu))

print('\nPopulation GCN fusion regularization search',flush=True)
for fold,(trloc,valoc) in enumerate(outer,1):
 tr,va=dev[trloc],dev[valoc];inner_fit,inner_stop=gcn.stratified_site_validation(site,y,tr,SEED+100+fold)
 inner_results=[]
 for ci,cfg in enumerate(GCN_GRID):
  xfit,xstop=make_gcn_features(inner_fit,inner_stop,cfg['kf'],cfg['kt'])
  _,s,_=fit_gcn(xfit,y[inner_fit],site[inner_fit],xstop,site[inner_stop],cfg,SEED+1000+fold*10+ci)
  inner_results.append(roc_auc_score(y[inner_stop],s))
 cfg=GCN_GRID[int(np.argmax(inner_results))];xtr,xva=make_gcn_features(tr,va,cfg['kf'],cfg['kt']);st,sv,model=fit_gcn(xtr,y[tr],site[tr],xva,site[va],cfg,SEED+3000+fold);mt,mv=metrics(y[tr],st),metrics(y[va],sv)
 fold_rows.append({'model':'Regularized Population GCN fusion','fold':fold,'n_train':len(tr),'n_validation':len(va),'training_accuracy':mt['accuracy'],'validation_accuracy':mv['accuracy'],'validation_balanced_accuracy':mv['balanced_accuracy'],'validation_auc':mv['auc'],'selected_config':json.dumps(cfg),'inner_auc_by_config':json.dumps(inner_results)})
 pd.DataFrame(fold_rows).to_csv(OUT/'outer_fold_metrics_progress.csv',index=False)
 print(f' fold {fold}: train={mt["accuracy"]:.3f}, val={mv["accuracy"]:.3f}, config={cfg}',flush=True)
# Final GCN setting selection and one NYU evaluation.
fit,stop=gcn.stratified_site_validation(site,y,dev,9900);inner_results=[]
for ci,cfg in enumerate(GCN_GRID):
 xfit,xstop=make_gcn_features(fit,stop,cfg['kf'],cfg['kt']);_,s,_=fit_gcn(xfit,y[fit],site[fit],xstop,site[stop],cfg,SEED+9000+ci);inner_results.append(roc_auc_score(y[stop],s))
cfg=GCN_GRID[int(np.argmax(inner_results))];xtr,xnyu=make_gcn_features(dev,nyu,cfg['kf'],cfg['kt']);strn,snyu,model=fit_gcn(xtr,y[dev],site[dev],xnyu,site[nyu],cfg,SEED+9999);torch.save({'state_dict':model.state_dict(),'config':cfg,'modalities':['fmri','t1']},MODEL_DIR/'regularized_population_gcn_fusion.pt');mm=metrics(y[nyu],snyu);final_rows.append({'model':'Regularized Population GCN fusion','selected_config':json.dumps(cfg),**mm});predrows.extend({'model':'Regularized Population GCN fusion','sub_id':int(ids[i]),'y_true':int(y[i]),'site':site[i],'score':float(s),'y_pred':int(s>=0)} for i,s in zip(nyu,snyu))

fold=pd.DataFrame(fold_rows);test=pd.DataFrame(final_rows);pred=pd.DataFrame(predrows);fold.to_csv(OUT/'outer_fold_metrics.csv',index=False);test.to_csv(OUT/'nyu_test_metrics.csv',index=False);pred.to_csv(OUT/'nyu_test_predictions.csv',index=False)
summary=[]
for name,g in fold.groupby('model',sort=False):
 q=test[test.model==name].iloc[0];summary.append({'model':name,'cv_training_accuracy_mean':g.training_accuracy.mean(),'cv_validation_accuracy_mean':g.validation_accuracy.mean(),'cv_validation_accuracy_sd':g.validation_accuracy.std(ddof=1),'cv_validation_auc_mean':g.validation_auc.mean(),'nyu_test_accuracy':q.accuracy,'nyu_test_balanced_accuracy':q.balanced_accuracy,'nyu_test_auc':q.auc,'nyu_sensitivity':q.sensitivity,'nyu_specificity':q.specificity,'selected_final_parameters':q.get('selected_C',q.get('selected_config',''))})
summary=pd.DataFrame(summary).sort_values('nyu_test_accuracy',ascending=False);summary.to_csv(OUT/'model_summary.csv',index=False)
meta={'development_n':int(len(dev)),'nyu_test_n':int(len(nyu)),'cv':'Nested five-fold site-grouped outer validation; inner site holdout chooses regularization.','nyu':'Held out from tuning and fitting, then tested after refitting on all 814 non-NYU subjects. NYU has been seen in earlier project work.','svm':'RFE feature counts fixed at 4,000 fMRI edges and 800 T1 features; C tuned over 0.001, 0.01, 0.1, 1.0.','gcn_grid':GCN_GRID,'gcn_note':'Smaller selected-feature counts, smaller hidden layers, higher dropout/weight decay, and fewer epochs test stronger regularization.'}
(OUT/'protocol.json').write_text(json.dumps(meta,indent=2)+'\n')
print('\nREGULARIZED TOP MODELS\n'+summary[['model','cv_training_accuracy_mean','cv_validation_accuracy_mean','cv_validation_accuracy_sd','nyu_test_accuracy','nyu_test_balanced_accuracy','nyu_test_auc','selected_final_parameters']].to_string(index=False,float_format=lambda z:f'{z:.3f}'),flush=True)
