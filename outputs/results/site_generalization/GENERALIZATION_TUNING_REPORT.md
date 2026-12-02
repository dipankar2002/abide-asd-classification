# Site-generalization tuning results

## What was tested

The 814 non-NYU participants were used for nested five-fold validation, with entire acquisition sites held out in each outer fold. NYU (175 participants: 100 TD and 75 ASD) was excluded from selecting model settings and scored after the settings were frozen. Because NYU was evaluated in earlier project experiments, it is not a completely untouched test set across the full project history.

The new search tuned the number of selected CC200 connectivity edges, SVM complexity, and the decision threshold using only site-grouped inner folds. A second search constrained the model to a simpler linear SVM, fewer features, and optional site-size weighting. Feature selection and scaling were refit inside each training fold.

## Results

| Model | CV training accuracy | Site-validation accuracy | NYU test accuracy | NYU balanced accuracy | NYU AUC | Train–validation gap |
|---|---:|---:|---:|---:|---:|---:|
| RFE-RBF-SVM, fMRI (previous leading model) | 100.0% | 63.7% ± 3.8% | **76.6%** | 75.8% | 0.815 | 36.3 points |
| Tuned linear SVM (new search) | 99.1% | **66.0% ± 6.0%** | 73.1% | 72.0% | 0.804 | 33.1 points |
| Site-weighted, low-feature linear SVM | **83.3%** | 64.8% ± 5.0% | 68.6% | 69.3% | 0.773 | **18.5 points** |
| Regularized population GCN fusion (previous run) | 87.6% | 64.1% ± 3.4% | 69.7% | 70.2% | 0.778 | 23.5 points |

The training–validation gap is the difference between mean outer-fold training accuracy and mean held-out-site accuracy. It is a useful warning sign, but it is not itself a score of the model's clinical usefulness.

## What this means

- The site-weighted linear SVM reduced the training–validation gap substantially. Its validation accuracy was slightly above the old RFE-SVM, but its NYU accuracy was lower.
- The new tuned linear SVM improved mean site-validation accuracy over the RFE-SVM, and reached 73.1% on NYU. Its training accuracy remains very high, so it did not remove the overfitting concern.
- The RFE-RBF-SVM still has the highest NYU accuracy, but it also has the largest train–validation gap.
- **No tested model improved training, validation, and NYU test accuracy at the same time.** The data do not support claiming that overfitting has been solved or that a 75%+ result will generalize to every acquisition site.

## Recommendation

If the priority is the highest observed NYU score, retain the RFE-RBF-SVM as the current demo candidate and clearly report the lower site-validation result. If the priority is a smaller train–validation gap, show the site-weighted linear SVM as a comparison model, while reporting its lower NYU result. Do not change the selected model based on NYU alone; model selection should be based on site-grouped validation.

The detailed new results are in `outer_fold_metrics.csv`, `outer_validation_predictions.csv`, `nyu_test_metrics.csv`, and `nyu_test_predictions.csv` in this folder. The second experiment is in `../site_weighting/`. Reproducible run scripts are `codes/tune_site_generalization_svm.py` and `codes/tune_site_weighted_svm.py`.
