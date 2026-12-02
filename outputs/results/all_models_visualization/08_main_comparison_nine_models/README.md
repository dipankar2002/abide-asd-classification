# Main nine-model comparison

The selected regularized fMRI RFE-RBF-SVM, six other baseline configurations (two SVM, three GCN, one ST-GCN), plus 1D-CNN and GC-GRU. All use 814 non-NYU participants for five-fold site-grouped development and the same 175-person NYU holdout. The input types differ: SVM/GCN/ST-GCN runs use their saved connectivity or T1 feature inputs; the 1D-CNN and GC-GRU use CC200 ROI time-series. Read this as a comparison of project model configurations, with different input representations, not as an isolated architecture-only study.

Figures: `train_validation_test_accuracy.png`, `nyu_roc_curves.png`, and `confusion_matrices_all_nine.png`. Per-model confusion/ROC figures are in `per_model/`; classification statistics are in `classification_reports.csv`.

The selected model's 100% final refit training score is in `classification_reports.csv`; this is an in-sample score. Its mean site-grouped CV validation is 59.2%, and NYU accuracy is 76.6%.
