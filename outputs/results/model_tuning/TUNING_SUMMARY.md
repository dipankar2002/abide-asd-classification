# Hyperparameter tuning summary

Tuning used all 814 non-NYU participants. Candidate settings were selected using inner site-grouped folds; outer site-grouped folds estimate validation performance. Each final selected estimator was fit on all 814 participants and evaluated on NYU (175 people: 100 TD and 75 ASD). NYU was not used to choose settings.

## Highest NYU test accuracy

| Rank | Model | CV validation accuracy | NYU test accuracy | NYU balanced accuracy | NYU AUC |
|---:|---|---:|---:|---:|---:|
| 1 | Reference svm_fmri | 63.7% ± 3.8% | 76.6% | 75.8% | 0.815 |
| 2 | Reference svm_fusion | 64.5% ± 5.0% | 75.4% | 75.2% | 0.826 |
| 3 | Tuned Population GCN fusion | 64.4% ± 3.5% | 74.9% | 74.0% | 0.807 |
| 4 | Tuned Population GCN fmri | 64.3% ± 4.0% | 72.6% | 71.3% | 0.775 |
| 5 | Reference gcn_fusion | 64.5% ± 4.8% | 72.0% | 70.7% | 0.788 |

## What changed

The highest NYU accuracy is still the previously evaluated RFE-based fMRI RBF-SVM (76.6%). The fMRI+T1 RFE-SVM scored 75.4% accuracy and the highest AUC (0.826).

The newly tuned population GCN using fMRI+T1 reached 74.9% NYU accuracy, 74.0% balanced accuracy, and 0.807 AUC. This is 2.9 percentage points above the previous fixed GCN-fusion result (72.0%). The tuned fMRI-only GCN reached 72.6% NYU accuracy. The best newly tuned conventional model was RBF-SVM at 69.7% NYU accuracy; tuned linear SVM had the highest mean validation accuracy among the new conventional candidates (66.7%) and NYU AUC 0.793.

The tuned GCN settings were selected from a small grid: hidden units 32/64/128, dropout 0.50/0.65, weight decay 0.005/0.02, and 12/20 epochs. The best final fusion setting was 32 hidden units, 0.50 dropout, 0.005 weight decay, and 20 epochs.

## Cautions

The best GCN fusion has 99.9% training accuracy versus 64.4% site-grouped validation, so overfitting remains. The RFE SVM references also have 100% training accuracy and about 64% validation. NYU has appeared in earlier project analyses; do not present it as first-look external validation or tune more settings against it.

ST-GCN, 1D-CNN, and GC-GRU remain weaker in the existing runs and were not included in this hyperparameter grid. The earlier ST-GCN results were near or below chance; large searches on those models could fit noise with this sample size. No accuracy was fabricated.
