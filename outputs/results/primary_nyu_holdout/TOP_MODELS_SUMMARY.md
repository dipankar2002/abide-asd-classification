# Best five models on the NYU held-out site

Models were trained on all 814 non-NYU participants. NYU (175 participants: 100 TD, 75 ASD) was held out from fitting and model selection. Five-fold validation grouped participants by site. The table is sorted by NYU test accuracy.

| Rank | Model | CV train accuracy | Site-grouped CV validation | NYU test accuracy | NYU balanced accuracy | NYU AUC |
|---:|---|---:|---:|---:|---:|---:|
| 1 | svm_fmri | 100.0% | 63.7% ± 3.8% | 76.6% | 75.8% | 0.815 |
| 2 | svm_fusion | 100.0% | 64.5% ± 5.0% | 75.4% | 75.2% | 0.826 |
| 3 | gcn_fusion | 93.7% | 64.5% ± 4.8% | 72.0% | 70.7% | 0.788 |
| 4 | gcn_fmri | 97.3% | 64.0% ± 5.2% | 60.0% | 63.0% | 0.747 |
| 5 | svm_t1 | 93.9% | 54.0% ± 5.2% | 59.4% | 59.0% | 0.620 |

The fMRI RBF-SVM is the top model by NYU accuracy (76.6%; 81 TN, 19 FP, 22 FN, 53 TP). The fMRI+T1 SVM has 75.4% accuracy and the highest AUC (0.826).

Training accuracy for the top SVMs is 100%, while site-grouped validation is about 64%. This gap indicates overfitting and means the NYU result should be described as performance on one held-out site, not as guaranteed performance on new hospitals or individuals. NYU results have also been viewed in earlier project work, so this is not an untouched test cohort across the entire project history.

Use the fMRI RBF-SVM as the accuracy leader for the demo and present the fMRI+T1 SVM as the strongest ranking model by AUC. Keep both validation and NYU figures in the presentation. Do not tune thresholds or model settings on NYU to push the number higher.
