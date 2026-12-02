"""Small nested site-grouped search for population GCN, NYU held out."""
import importlib,json
from pathlib import Path
import numpy as np,pandas as pd,torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score,balanced_accuracy_score,roc_auc_score,confusion_matrix

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/results/model_tuning';OUT.mkdir(exist_ok=True)
SEED=42;DEV=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(4)
gcn=importlib.import_module('population_gcn')
f=np.load(ROOT/'outputs/data/cc200_fmri/dataset.npz',allow_pickle=True);t=np.load(ROOT/'outputs/data/cc200_t1/dataset.npz',allow_pickle=True)
ti={int(s):i for i,s in enumerate(t['sub_id'])};pairs=[(i,ti[int(s)]) for i,s in enumerate(f['sub_id']) if int(s) in ti];fi,tj=np.asarray(pairs).T
for k in ('y','site'):
    if not np.array_equal(f[k][fi].astype(str),t[k][tj].astype(str)): raise ValueError(k+' mismatch')
Xf=np.tanh(f['X'][fi]).astype('float32');Xt=t['X'][tj].astype('float32');y=f['y'][fi].astype(int);site=f['site'][fi].astype(str);ids=f['sub_id'][fi].astype(int)
dev=np.flatnonzero(site!='NYU');nyu=np.flatnonzero(site=='NYU');yd=y[dev];sd=site[dev]
configs=[{'hidden':32,'dropout':.5,'weight_decay':.005,'epochs':20},
         {'hidden':64,'dropout':.5,'weight_decay':.005,'epochs':20},
         {'hidden':64,'dropout':.65,'weight_decay':.02,'epochs':20},
         {'hidden':128,'dropout':.65,'weight_decay':.02,'epochs':12}]
modalities=['fmri','fusion']

def features(tr,ev,mod):
    xt,allx,_=gcn.select_features(Xf,Xt,y,tr,mod,2000,400 if mod=='fusion' else 800)
    return xt,allx[ev]
def fit_scores(xtr,ytr,str_,xev,sev,conf,seed):
    torch.manual_seed(seed);A=gcn.make_graph(str_,DEV);Ae=gcn.make_graph(sev,DEV)
    xt=torch.tensor(xtr,dtype=torch.float32,device=DEV);yt=torch.tensor(ytr,dtype=torch.long,device=DEV);xe=torch.tensor(xev,dtype=torch.float32,device=DEV)
    model=gcn.PopulationGCN(xtr.shape[1],hidden=conf['hidden'],dropout=conf['dropout']).to(DEV)
    opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=conf['weight_decay']);lossf=nn.CrossEntropyLoss()
    for _ in range(conf['epochs']):
        model.train();opt.zero_grad(set_to_none=True);loss=lossf(model(xt,A),yt);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2);opt.step()
    model.eval()
    with torch.no_grad():
        a=model(xt,A);b=model(xe,Ae)
    return (a[:,1]-a[:,0]).cpu().numpy(),(b[:,1]-b[:,0]).cpu().numpy()
def metric(yv,s):
    pred=s>=0;tn,fp,fn,tp=confusion_matrix(yv,pred,labels=[0,1]).ravel()
    return {'accuracy':float(accuracy_score(yv,pred)),'balanced_accuracy':float(balanced_accuracy_score(yv,pred)),'auc':float(roc_auc_score(yv,s)),'sensitivity':float(tp/max(tp+fn,1)),'specificity':float(tn/max(tn+fp,1)),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

outer=list(StratifiedGroupKFold(5,shuffle=True,random_state=SEED).split(np.zeros(len(dev)),yd,groups=sd))
rows=[]; nyu_rows=[]
for modality in modalities:
  print('\nPopulation GCN:',modality,flush=True)
  for fold,(trloc,valoc) in enumerate(outer,1):
    tr,va=dev[trloc],dev[valoc]
    inner=list(StratifiedGroupKFold(2,shuffle=True,random_state=SEED+fold).split(np.zeros(len(tr)),y[tr],groups=site[tr]))
    means=[]
    for ci,conf in enumerate(configs):
      aucs=[]
      for j,(itr,iva) in enumerate(inner,1):
        fit,ev=tr[itr],tr[iva];xfit,xall=features(fit,ev,modality)
        _,s=fit_scores(xfit,y[fit],site[fit],xall,site[ev],conf,SEED+fold*100+ci*10+j)
        aucs.append(roc_auc_score(y[ev],s))
      means.append(float(np.mean(aucs)))
    selected=int(np.argmax(means));conf=configs[selected]
    xtr,xall=features(tr,va,modality);st,sv=fit_scores(xtr,y[tr],site[tr],xall,site[va],conf,SEED+1000+fold)
    mt,mv=metric(y[tr],st),metric(y[va],sv)
    rows.append({'model':'Tuned Population GCN '+modality,'fold':fold,'n_train':len(tr),'n_validation':len(va),'training_accuracy':mt['accuracy'],'validation_accuracy':mv['accuracy'],'validation_balanced_accuracy':mv['balanced_accuracy'],'validation_auc':mv['auc'],'selected_inner_config':json.dumps(conf),'inner_config_auc_means':json.dumps(means)})
    pd.DataFrame(rows).to_csv(OUT/'gcn_outer_fold_metrics_progress.csv',index=False)
    print(f' fold {fold}: val={mv["accuracy"]:.3f}, AUC={mv["auc"]:.3f}, config={conf}',flush=True)
  # Final configuration selection uses only development sites; NYU is untouched.
  inner=list(StratifiedGroupKFold(3,shuffle=True,random_state=SEED+9000).split(np.zeros(len(dev)),y[dev],groups=site[dev]));means=[]
  for ci,conf in enumerate(configs):
    aucs=[]
    for j,(itr,iva) in enumerate(inner,1):
      fit,ev=dev[itr],dev[iva];xfit,xall=features(fit,ev,modality)
      _,s=fit_scores(xfit,y[fit],site[fit],xall,site[ev],conf,SEED+10000+ci*10+j)
      aucs.append(roc_auc_score(y[ev],s))
    means.append(float(np.mean(aucs)))
  conf=configs[int(np.argmax(means))];xtr,xall=features(dev,nyu,modality);st,s=fit_scores(xtr,y[dev],site[dev],xall,site[nyu],conf,SEED+20000)
  m=metric(y[nyu],s);nyu_rows.append({'model':'Tuned Population GCN '+modality,'best_config':json.dumps(conf),'inner_cv_auc_mean':max(means),**m})
  pd.DataFrame(nyu_rows).to_csv(OUT/'gcn_nyu_metrics_progress.csv',index=False)

cvdf=pd.DataFrame(rows);nt=pd.DataFrame(nyu_rows);cvdf.to_csv(OUT/'gcn_outer_fold_metrics.csv',index=False);nt.to_csv(OUT/'gcn_nyu_test_metrics.csv',index=False)
new=[]
for name,g in cvdf.groupby('model',sort=False):
 q=nt[nt.model==name].iloc[0];new.append({'model':name,'cv_training_accuracy_mean':g.training_accuracy.mean(),'cv_validation_accuracy_mean':g.validation_accuracy.mean(),'cv_validation_accuracy_sd':g.validation_accuracy.std(ddof=1),'cv_validation_auc_mean':g.validation_auc.mean(),'nyu_test_accuracy':q.accuracy,'nyu_test_balanced_accuracy':q.balanced_accuracy,'nyu_test_auc':q.auc,'best_final_config':q.best_config})
gdf=pd.DataFrame(new);gdf.to_csv(OUT/'gcn_tuned_summary.csv',index=False)
old=pd.read_csv(OUT/'combined_leaderboard.csv');old=old[~old.model.str.contains('Tuned Population GCN')]
old=pd.concat([old,gdf],ignore_index=True,sort=False).sort_values('nyu_test_accuracy',ascending=False);old.to_csv(OUT/'combined_leaderboard.csv',index=False);old.head(10).to_csv(OUT/'top10_models_by_nyu_accuracy.csv',index=False)
print('\nTUNED GCN RESULTS\n'+gdf[['model','cv_training_accuracy_mean','cv_validation_accuracy_mean','cv_validation_accuracy_sd','nyu_test_accuracy','nyu_test_balanced_accuracy','nyu_test_auc','best_final_config']].to_string(index=False,float_format=lambda q:f'{q:.3f}'),flush=True)
