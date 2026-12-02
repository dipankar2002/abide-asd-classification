# Regularization check for the leading models

## Purpose

This experiment tested whether stronger regularization could reduce the gap between training performance and held-out-site performance. It used 814 non-NYU participants for development, nested five-fold site-grouped validation, and 175 NYU participants for a final test. NYU was not used to choose parameters in this run, but it has appeared in earlier project experiments, so it is not a fully untouched external test anymore.

## Results

| Model | CV train accuracy | Site-validation accuracy | NYU test accuracy | NYU balanced accuracy | NYU AUC |
|---|---:|---:|---:|---:|---:|
| RFE-RBF-SVM, fMRI (previous run) | 100.0% | 63.7% ± 3.8% | 76.6% | 75.8% | 0.815 |
| RFE-RBF-SVM, fMRI (regularization search) | 90.6% | 59.2% ± 8.1% | 76.6% | 75.8% | 0.815 |
| RFE-RBF-SVM, fMRI + T1 (previous run) | 100.0% | 64.5% ± 5.0% | 75.4% | 75.2% | 0.826 |
| RFE-RBF-SVM, fMRI + T1 (regularization search) | 100.0% | 64.5% ± 5.0% | 75.4% | 75.2% | 0.826 |
| Population GCN fusion (previous tuned run) | 99.9% | 64.4% ± 3.5% | 74.9% | not recorded here | 0.807 |
| Population GCN fusion (stronger regularization) | 87.6% | 64.1% ± 3.4% | 69.7% | 70.2% | 0.778 |

CV train values are the average training accuracy inside each outer fold; they are not the final model's score on a separate training set. Site-validation values are more useful for assessing generalization to unseen acquisition sites.

## Interpretation

- Stronger regularization reduced the GCN's average fold-training accuracy by about 12 percentage points, while site-validation accuracy stayed nearly the same. NYU accuracy fell from 74.9% to 69.7%, so this is not a better final model.
- The fMRI SVM's training accuracy fell, but its site-validation accuracy also fell and became less consistent across folds. NYU performance did not change. This does not establish a useful improvement.
- The fMRI + T1 SVM continued to select C=1 and its results were unchanged, so this search did not reduce its overfitting.
- No result supports claiming that regularization solved overfitting or that any model is guaranteed to reach a target accuracy.

## Recommendation

Keep the fMRI RFE-RBF-SVM as the current demo candidate because it retains the strongest NYU accuracy in this comparison (76.6%). Describe it as a prototype with a site-generalization gap, not as a clinically usable diagnostic tool. Do not replace it with the more strongly regularized GCN based on this run. For the final report, show the site-grouped validation results alongside NYU results and explain that the two measure different test conditions.

Detailed fold-level values and NYU confusion counts are in `outer_fold_metrics.csv` and `nyu_test_metrics.csv`; the full experiment definition is in `protocol.json`.
