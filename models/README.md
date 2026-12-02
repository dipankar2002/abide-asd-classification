# Saved models

- `demo_cc200_svm.joblib`: complete calibrated SVM pipeline used by the local upload GUI.
- `rfe_svm_fmri_strong_regularization.joblib`: fitted fMRI RFE-RBF-SVM research model.
- `rfe_svm_fmri_t1.joblib`: fitted fMRI+T1 RFE-RBF-SVM research model.
- `tuned_linear_svm.joblib`: fitted linear SVM from the site-generalization comparison.
- `population_gcn_fusion_strong_regularization.pt`: GCN weights and configuration. This is a research checkpoint; it requires the matching fold-fitted feature-selection/scaling procedure and is not a stand-alone upload model.

The compact RBF-SVM and compact GCN from the overfit-reduction follow-up were not saved as inference artifacts; their NYU predictions/results are retained under `outputs/results/overfit_reduction/`.
