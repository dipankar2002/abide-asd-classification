# Code guide

Run scripts from the project root with `python codes/<script>.py`.

- `local_prediction_gui.py`: start the browser demo.
- `train_demo_model.py`: retrain the calibrated GUI SVM.
- `build_fmri_dataset.py`, `download_pcp_timeseries.py`: build fMRI connectivity features.
- `build_t1_features.py`: build FreeSurfer T1 features.
- `tune_classifiers_site_cv.py`, `tune_population_gcn_site_cv.py`: tune SVM and population GCN using site-grouped CV.
- `regularize_final_models.py`: stronger regularization for SVM and fusion GCN.
- `autoencoder_hybrids_validation.py`: train AE + RBF-SVM and AE + population-GCN; compare site-grouped 5-fold, leave-one-site-out, and random 80:20 validation, then score the held-out NYU set.
- `evaluate_fmri_t1_late_fusion.py`: evaluate a separate fMRI-SVM + T1-SVM score-level hybrid on matched participants.
- `evaluate_linear_rbf_score_fusion.py`: evaluate score fusion between the saved linear and RBF SVMs.
- `reduce_overfitting.py`: compact-model training/validation sweep without NYU.
- `test_compact_models.py`: evaluate compact SVM and GCN on NYU after selection is frozen.
- `dong_hbm_replication.py`, `population_gcn.py`, `classify_models.py`: model implementations.
- `requirements_gui.txt`: dependencies to run the local demo. `requirements.txt`: full analysis dependencies.
