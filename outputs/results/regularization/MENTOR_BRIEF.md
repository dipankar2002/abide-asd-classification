# Mentor briefing: selected fMRI model

## Final model for the current project version

**Current selected model: RFE + RBF-kernel SVM using resting-state fMRI functional-connectivity features.** The input starts with CC200 ROI time-series; pairwise connectivity is represented by 19,900 edge features, then Recursive Feature Elimination selects 4,000 features. The selected SVM uses an RBF kernel with `C=1`.

## Data and evaluation

- 814 non-NYU participants were used for development and nested five-fold site-grouped cross-validation across 19 sites.
- 175 NYU participants (100 TD, 75 ASD) were held out for the final test in this run.
- Scaling and feature selection were fitted within each training fold. NYU was excluded from fitting, feature selection, and tuning in this run. NYU has appeared in earlier project experiments, so describe it as the held-out NYU test for this run, not as a never-before-seen independent cohort for the entire project.

## Results for this selected model

| Measure | Result |
|---|---:|
| Training accuracy of the final model fitted on all 814 development participants | **100.0%** |
| Mean training accuracy within the five CV folds | 90.6% |
| Mean site-grouped validation accuracy | 59.2% (SD 8.1 percentage points) |
| NYU test accuracy | 76.6% (134/175 correct) |
| NYU balanced accuracy | 75.8% |
| NYU ROC AUC | 0.815 |
| ASD precision / recall / F1 | 73.6% / 70.7% / 72.1% |
| TD precision / recall / F1 | 78.6% / 81.0% / 79.8% |

The final model fitted on all 814 non-NYU participants predicts all 814 correctly when evaluated back on those same fitting participants (100.0% resubstitution training accuracy). This is an in-sample score and will be optimistic. Separately, the five outer-fold training accuracies were 52.8%, 100%, 100%, 100%, 100%, averaging 90.6%; fold validation accuracies were 45.8%, 61.1%, 64.0%, 58.8%, 66.5%, averaging 59.2%. The average CV training score and the final all-data in-sample score answer different questions. The low and variable site-validation accuracy means the generalization gap remains a concern; do not say overfitting is gone.

NYU confusion counts (true rows, predicted columns; TD then ASD):

| | Predicted TD | Predicted ASD |
|---|---:|---:|
| True TD | 81 | 19 |
| True ASD | 22 | 53 |

## Mentor checklist

- **1. Are the `.1D` files time-series, and can they be visualized as signals?** Yes: each ROI has a sequence of BOLD values over scan time. The matched `.1D` time-series were used for the new 1D-CNN and GC-GRU runs.
- **2. What if NYU is omitted?** This run keeps NYU out of development and evaluates it separately. The 814 non-NYU participants are used for development; NYU (175 participants) is the holdout test.
- **3. Five-fold validation and fold scores?** Done; exact values are above and the fold plot is in `mentor_figures/train_validation_5fold.png`. The final full-fit training score is separately 100%.
- **4. Model comparison including 1D-CNN, ST-GCN, GC-GRU and earlier models?** Results are saved for the seven baseline configurations plus 1D-CNN and GC-GRU. All use 814 non-NYU participants for five-fold site-grouped development and the same 175-person NYU holdout. Input representations differ: the CNN and GC-GRU use ROI time-series; baseline models use their existing connectivity/T1 features.
- **5. Classification report?** Done for the nine-model comparison: precision, recall/sensitivity, specificity, F1, accuracy, balanced accuracy, and AUC are in the comparison CSV. Fold training and validation scores are also recorded. Two tuned population-GCN variants in a separate tuning run have only aggregate test metrics, so their ROC curves cannot be reconstructed.
- **6. Train/validation/test, ROC, and confusion-matrix figures?** Done for the nine-model comparison. See the combined comparison folder below and per-model reports/figures.

## Added time-series model results

| Model | Mean CV training accuracy | Mean site-validation accuracy | NYU test accuracy | NYU AUC | Final fit training accuracy |
|---|---:|---:|---:|---:|---:|
| 1D-CNN | 100.0% | 56.6% ± 1.3% | 65.1% | 0.721 | 100.0% |
| GC-GRU | 52.6% | 48.7% ± 3.3% | 53.7% | 0.497 | 50.9% |

These are initial fixed-setting experiments (12 epochs each). The 1D-CNN overfits its training participants; the GC-GRU performed near chance in this run. Neither replaces the selected SVM.

## Suggested short explanation

“I selected the regularized fMRI RBF-SVM for this project version. It was developed on 814 participants from non-NYU sites, with five-fold site-grouped validation, and then evaluated on 175 NYU participants. The final model predicts its own 814 training cases at 100%, which is an in-sample score. The mean held-out-site validation accuracy was 59.2%, and NYU test accuracy was 76.6% with 0.815 AUC. The gap means generalization varies across sites and overfitting remains a limitation. I’m reporting all three scores and treating this as a research demo, not a diagnostic tool.”

## Figures

- `mentor_figures/train_validation_5fold.png`
- `mentor_figures/train_validation_test_accuracy.png`
- `mentor_figures/nyu_test_roc.png`
- `mentor_figures/nyu_test_confusion_matrix.png`
- `../all_models_visualization/08_main_comparison_nine_models/` (combined nine-model accuracy, ROC, confusion matrices, and classification report)
- `../timeseries_deep_models/` (fold metrics, NYU test metrics/predictions, and training protocol)

The final full-fit training score is in `final_model_training_metrics.json`. The train/validation/test comparison is in `train_validation_test_accuracy.csv`. Other machine-readable values are in `mentor_report_metrics.json`; detailed fold and test results are in `outer_fold_metrics.csv` and `nyu_test_metrics.csv`.
