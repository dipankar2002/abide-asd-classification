ABIDE ASD vs TD evaluation summary

Protocol: NYU (175 participants: 75 ASD, 100 TD) was excluded from training, feature selection, model/epoch selection, and five-fold validation. Five-fold StratifiedGroupKFold used the other 814 participants across 19 sites, keeping each site together in a fold. Every scaler and feature selector is fitted using only the training portion of its fold. The saved fold table contains actual calculated results, not values transcribed from rounded console output.

Files:
- model_summary.csv: cross-validation averages and final NYU test accuracy/AUC.
- fold_metrics.csv: actual training and validation accuracy, balanced accuracy, AUC, and fold sizes for every fold.
- nyu_final_test_metrics.csv: final NYU metrics.
- nyu_final_test_predictions.csv: individual NYU predictions and scores.
- nyu_final_test_confusion_counts.csv: final confusion counts.
- cv_vs_nyu_accuracy.png: validation and held-out test accuracy chart.

Result: ST-GCN did not improve performance in this initial setup. Its validation accuracy and held-out NYU result were close to chance or worse. The strongest final NYU accuracy was SVM fMRI (76.6%); SVM fMRI+T1 achieved the highest AUC (0.826) with 75.4% accuracy.
