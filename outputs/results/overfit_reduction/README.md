# Three-model overfitting comparison

These are existing nested site-grouped evaluation results on the same 814-person non-NYU development cohort. Mean fold training and held-out-site validation accuracy are used to compare overfitting. NYU test accuracy is included for reference only and was not used to choose settings.

| Model | CV training | Site validation | Train-validation gap | NYU test (reference) |
|---|---:|---:|---:|---:|
| fMRI RBF-SVM (stronger regularization) | 90.6% | 59.2% | 31.3 points | 76.6% |
| Tuned linear SVM | 93.3% | 66.7% | 26.6 points | 68.6% |
| Population GCN fMRI+T1 (stronger regularization) | 87.6% | 64.1% | 23.5 points | 69.7% |

## Reading this comparison

- The regularized fusion GCN has the smallest train-validation gap among these three (23.5 points), with 64.1% site validation accuracy.
- The tuned linear SVM has the highest site validation accuracy (66.7%) and a smaller gap (26.6 points) than the original RBF-SVM reference.
- The strongly regularized RBF-SVM still has a 31.3-point gap; its 76.6% NYU test score does not cancel that gap.
- NYU accuracy is shown only as context. Settings should be selected using development-site validation, not the NYU result.

## Source results

- `../regularization/model_summary.csv`
- `../model_tuning/tuned_model_summary.csv`
