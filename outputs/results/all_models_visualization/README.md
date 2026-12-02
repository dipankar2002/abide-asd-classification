# Mentor evaluation visualizations

This folder contains matching evaluation graphics for every saved model experiment with usable results. Each experiment has separate train/validation/NYU test accuracy, NYU ROC curves where participant-level scores exist, confusion matrices, and classification reports. Different experiments are separated because they used different tuning settings.

## Experiment folders

- `01_primary_nyu_holdout/`: 7 baseline SVM, GCN, and ST-GCN variants evaluated with the same NYU holdout.
- `02_model_tuning/`: tuned classical ML variants and tuned GCN variants. The tuned GCN participant-level scores were not saved, so their aggregate metrics/confusion counts are shown but their ROC curves cannot be reconstructed.
- `03_regularization/`: three stronger-regularization candidates.
- `04_compact_models/`: two compact candidates.
- `05_site_generalization/` and `06_site_weighting/`: separate threshold/site-weighting experiments.
- `07_timeseries_deep_models/`: 1D-CNN and GC-GRU trained directly from CC200 ROI time-series.

- `08_main_comparison_nine_models/`: selected SVM plus eight alternatives with combined mentor figures and reports.
- `../timeseries_deep_models/signal_visualization/`: three ROI signal traces and the heatmap for all 200 ROIs in one sample.

The final selected RFE-RBF-SVM has a 100% resubstitution training score on the 814 participants used to fit it, 59.2% mean site-grouped validation accuracy, and 76.6% NYU holdout accuracy. The 100% is an in-sample result and signals overfitting; it is separate from the 90.6% mean training score across CV folds.

For the tuned population GCN variants in `02_model_tuning`, participant-level test scores were not saved; their ROC curves cannot be reconstructed from aggregate AUC alone.

`all_saved_model_classification_reports.csv` combines metrics for models with saved result artifacts. For the selected SVM's separate full-refit training metrics, see `../regularization/final_model_training_metrics.json`.
