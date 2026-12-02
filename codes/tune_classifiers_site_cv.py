"""Nested site-grouped hyperparameter tuning on all non-NYU participants.

All tuning/CV occurs inside the 814-person non-NYU pool. NYU is scored once
after the final settings are selected. The candidate estimators are
connectivity-based conventional models; previously evaluated GCN/temporal
models are included in the saved combined leaderboard for context.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'outputs/results/model_tuning'; OUT.mkdir(exist_ok=True)
SEED=42
f=np.load(ROOT/'outputs/data/cc200_fmri/dataset.npz',allow_pickle=True); t=np.load(ROOT/'outputs/data/cc200_t1/dataset.npz',allow_pickle=True)
ti={int(s):i for i,s in enumerate(t['sub_id'])}; pairs=[(i,ti[int(s)]) for i,s in enumerate(f['sub_id']) if int(s) in ti]; fi,tj=np.asarray(pairs).T
for k in ('y','site'):
    if not np.array_equal(f[k][fi].astype(str),t[k][tj].astype(str)): raise ValueError(f'{k} mismatch')
X=np.tanh(f['X'][fi]).astype('float32'); y=f['y'][fi].astype(int); site=f['site'][fi].astype(str); ids=f['sub_id'][fi].astype(int)
dev=np.flatnonzero(site!='NYU'); nyu=np.flatnonzero(site=='NYU'); Xd,yd,sd=X[dev],y[dev],site[dev]
outer=StratifiedGroupKFold(5,shuffle=True,random_state=SEED)

models={
 'Tuned RBF-SVM':(Pipeline([('scale',StandardScaler()),('select',SelectKBest(f_classif)),('clf',SVC(kernel='rbf',gamma='scale',class_weight='balanced'))]),{'select__k':[500,1000,2000],'clf__C':[.01,.1,1,10]}),
 'Tuned linear SVM':(Pipeline([('scale',StandardScaler()),('select',SelectKBest(f_classif)),('clf',LinearSVC(class_weight='balanced',dual='auto',max_iter=12000,random_state=SEED))]),{'select__k':[500,1000,2000,4000],'clf__C':[.0001,.001,.01]}),
 'Tuned logistic regression':(Pipeline([('scale',StandardScaler()),('select',SelectKBest(f_classif)),('clf',LogisticRegression(class_weight='balanced',solver='liblinear',max_iter=1500,random_state=SEED))]),{'select__k':[500,1000,2000],'clf__C':[.001,.01,.1,1]}),
 'Tuned Extra Trees':(Pipeline([('select',SelectKBest(f_classif)),('clf',ExtraTreesClassifier(n_estimators=300,max_features='sqrt',class_weight='balanced',n_jobs=2,random_state=SEED))]),{'select__k':[500,1000],'clf__min_samples_leaf':[2,5]}),
 'Tuned Random Forest':(Pipeline([('select',SelectKBest(f_classif)),('clf',RandomForestClassifier(n_estimators=300,max_features='sqrt',class_weight='balanced_subsample',n_jobs=2,random_state=SEED))]),{'select__k':[500,1000],'clf__min_samples_leaf':[2,5]}),
 'Tuned PCA-RBF-SVM':(Pipeline([('scale',StandardScaler()),('pca',PCA(svd_solver='randomized',random_state=SEED)),('clf',SVC(kernel='rbf',gamma='scale',class_weight='balanced'))]),{'pca__n_components':[32,64,128],'clf__C':[.01,.1,1]}),
}

def score(model,z):
    if hasattr(model,'decision_function'): return np.asarray(model.decision_function(z),float)
    return np.asarray(model.predict_proba(z)[:,1],float)-.5
def calc(yv,s):
    p=s>=0; tn,fp,fn,tp=confusion_matrix(yv,p,labels=[0,1]).ravel()
    return {'accuracy':float(accuracy_score(yv,p)),'balanced_accuracy':float(balanced_accuracy_score(yv,p)),
            'auc':float(roc_auc_score(yv,s)),'sensitivity':float(tp/max(tp+fn,1)),
            'specificity':float(tn/max(tn+fp,1)),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

rows=[]; test_rows=[]; test_preds=[]
for m_idx,(name,(pipe,grid)) in enumerate(models.items()):
    print(f'\n{name}',flush=True)
    for fold,(tr,va) in enumerate(outer.split(Xd,yd,sd),1):
        inner=StratifiedGroupKFold(3,shuffle=True,random_state=SEED+fold)
        splits=list(inner.split(Xd[tr],yd[tr],sd[tr]))
        search=GridSearchCV(pipe,grid,scoring='roc_auc',cv=splits,n_jobs=1,refit=True,error_score='raise')
        search.fit(Xd[tr],yd[tr])
        best=search.best_estimator_; trscore=score(best,Xd[tr]); vascore=score(best,Xd[va])
        mt,mv=calc(yd[tr],trscore),calc(yd[va],vascore)
        rows.append({'model':name,'fold':fold,'n_train':len(tr),'n_validation':len(va),
          'training_accuracy':mt['accuracy'],'validation_accuracy':mv['accuracy'],
          'validation_balanced_accuracy':mv['balanced_accuracy'],'validation_auc':mv['auc'],
          'best_inner_auc':float(search.best_score_),'best_parameters':json.dumps(search.best_params_)})
        print(f' fold {fold}: train={mt["accuracy"]:.3f}, validation={mv["accuracy"]:.3f}, AUC={mv["auc"]:.3f}, params={search.best_params_}',flush=True)
        pd.DataFrame(rows).to_csv(OUT/'outer_fold_metrics_progress.csv',index=False)
    # Final tuning on all 814 non-NYU cases; only after choices are frozen is NYU scored.
    final_cv=StratifiedGroupKFold(5,shuffle=True,random_state=SEED+9000+m_idx)
    final_splits=list(final_cv.split(Xd,yd,sd))
    final_search=GridSearchCV(pipe,grid,scoring='roc_auc',cv=final_splits,n_jobs=1,refit=True,error_score='raise')
    final_search.fit(Xd,yd); final_model=final_search.best_estimator_
    nyuscore=score(final_model,X[nyu]); mm=calc(y[nyu],nyuscore)
    test_rows.append({'model':name,'best_parameters':json.dumps(final_search.best_params_),**mm})
    test_preds.extend({'model':name,'sub_id':int(ids[i]),'site':site[i],'y_true':int(y[i]),'score':float(s),'y_pred':int(s>=0)} for i,s in zip(nyu,nyuscore))
    pd.DataFrame(test_rows).to_csv(OUT/'nyu_metrics_progress.csv',index=False)

fold=pd.DataFrame(rows); test=pd.DataFrame(test_rows); fold.to_csv(OUT/'outer_fold_metrics.csv',index=False); test.to_csv(OUT/'nyu_test_metrics.csv',index=False); pd.DataFrame(test_preds).to_csv(OUT/'nyu_test_predictions.csv',index=False)
summary=[]
for name,g in fold.groupby('model',sort=False):
    trow=test[test.model==name].iloc[0]
    summary.append({'model':name,'cv_training_accuracy_mean':g.training_accuracy.mean(),'cv_validation_accuracy_mean':g.validation_accuracy.mean(),'cv_validation_accuracy_sd':g.validation_accuracy.std(ddof=1),'cv_validation_auc_mean':g.validation_auc.mean(),'nyu_test_accuracy':trow.accuracy,'nyu_test_balanced_accuracy':trow.balanced_accuracy,'nyu_test_auc':trow.auc,'nyu_sensitivity':trow.sensitivity,'nyu_specificity':trow.specificity,'best_final_parameters':trow.best_parameters})
new=pd.DataFrame(summary)
# Append known same-cohort benchmarks. These use the same 814/175 site-held-out
# cohort, but preselected configurations rather than this new inner grid search.
base=pd.read_csv(ROOT/'outputs/results/primary_nyu_holdout/model_summary.csv')
known=[]
for _,r in base.iterrows():
    known.append({'model':'Reference '+r.model,'cv_training_accuracy_mean':r.cv_train_accuracy_mean,'cv_validation_accuracy_mean':r.cv_validation_accuracy_mean,'cv_validation_accuracy_sd':r.cv_validation_accuracy_sd,'cv_validation_auc_mean':r.cv_validation_auc_mean,'nyu_test_accuracy':r.nyu_test_accuracy,'nyu_test_balanced_accuracy':r.nyu_test_balanced_accuracy,'nyu_test_auc':r.nyu_test_auc,'nyu_sensitivity':np.nan,'nyu_specificity':np.nan,'best_final_parameters':'Previously evaluated fixed configuration; shown as reference.'})
combined=pd.concat([new,pd.DataFrame(known)],ignore_index=True).sort_values('nyu_test_accuracy',ascending=False)
combined.to_csv(OUT/'combined_leaderboard.csv',index=False)
meta={'development_n':int(len(dev)),'nyu_test_n':int(len(nyu)),'nyu_TD':int((y[nyu]==0).sum()),'nyu_ASD':int((y[nyu]==1).sum()),'cv':'Nested 5-fold StratifiedGroupKFold outer validation; 3-fold site-grouped GridSearchCV inside each outer training fold. All non-NYU participants are used across CV; NYU is excluded from all selection/fitting.','selection_metric':'Inner-fold ROC-AUC; outer validation and NYU use score cutoff 0 for accuracy reporting.','tuned_models':list(models),'caveat':'The NYU site has appeared in earlier project analyses, so these are not first-look external test results across project history. Reference models were evaluated previously on the same cohort.'}
(OUT/'protocol.json').write_text(json.dumps(meta,indent=2)+'\n')
print('\nNEW TUNED MODELS (sorted by NYU test accuracy)\n'+new.sort_values('nyu_test_accuracy',ascending=False)[['model','cv_training_accuracy_mean','cv_validation_accuracy_mean','cv_validation_accuracy_sd','nyu_test_accuracy','nyu_test_balanced_accuracy','nyu_test_auc']].to_string(index=False,float_format=lambda q:f'{q:.3f}'),flush=True)
print('\nCOMBINED LEADERBOARD\n'+combined[['model','cv_validation_accuracy_mean','nyu_test_accuracy','nyu_test_balanced_accuracy','nyu_test_auc']].head(10).to_string(index=False,float_format=lambda q:f'{q:.3f}'),flush=True)
