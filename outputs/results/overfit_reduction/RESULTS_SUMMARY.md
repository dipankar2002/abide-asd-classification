# Additional overfitting reduction sweep

## Evaluation setup

- Used 814 non-NYU participants from the matched fMRI/T1 cohort.
- Used five-fold `StratifiedGroupKFold` outer validation, keeping entire sites together.
- Selected model settings in two-fold site-grouped inner CV.
- NYU was excluded from model selection and was not scored in this experiment.
- Compared mean outer-fold training accuracy with mean held-out-site validation accuracy. A smaller gap can also mean underfitting, so validation accuracy must be considered with it.

## Results

| Model | CV training accuracy | Site validation accuracy | Train–validation gap | Site-validation AUC |
|---|---:|---:|---:|---:|
| fMRI RBF-SVM, compact feature/C search | 66.4% | 57.2% | 9.2 points | 0.646 |
| fMRI linear SVM, compact feature/C search | 90.5% | 61.7% | 28.8 points | 0.690 |
| Population GCN fMRI+T1, smaller model/feature search | 73.4% | 61.6% | 11.7 points | 0.687 |

## Interpretation

- The compact RBF-SVM and smaller fusion GCN substantially narrowed the gap compared with prior settings, but their validation accuracies fell. These settings appear too constrained to be the best-performing models.
- The additional linear-SVM search did not improve on the existing tuned linear SVM results (93.3% training, 66.7% validation).
- For a better balance between validation accuracy and gap, the existing tuned linear SVM remains the stronger candidate; for the smallest gap, the compact RBF-SVM has the smallest gap but only 57.2% validation accuracy.
- This experiment does not establish that the models are free from overfitting. It shows a trade-off: stronger constraints lower training fit, and overly strong constraints also lower validation performance.
- No NYU score was used or computed in this run.

## Files

- `model_summary.csv`: aggregate comparison.
- `fold_metrics.csv`: per-fold accuracies, AUCs, and selected settings.
- `protocol.json`: split and search protocol.
- `codes/reduce_overfitting.py`: reproducible training-only experiment.

## Follow-up NYU test (settings selected only on non-NYU sites)

After freezing the compact settings using development-only site-grouped CV, the two compact models were fit on all 814 non-NYU participants and scored on NYU. The linear SVM was excluded from this test.

| Model | NYU accuracy | NYU balanced accuracy | NYU AUC |
|---|---:|---:|---:|
| Compact fMRI RBF-SVM | 65.7% | 66.2% | 0.756 |
| Compact fMRI+T1 Population GCN | 64.0% | 66.5% | 0.749 |

The test scores are lower than the prior reference models (76.6% for RFE-RBF-SVM and 69.7% for stronger-regularized fusion GCN). This confirms that the smaller train-validation gaps came with lower performance on NYU. NYU was not used for choosing these compact configurations, but has appeared in earlier project analyses.

Detailed held-out predictions and the frozen model-selection protocol are in `compact_models_nyu_predictions.csv` and `compact_models_nyu_protocol.json`.
