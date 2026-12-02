# 1D-CNN and GC-GRU results

These models were trained directly on preprocessed ABIDE I CC200 ROI time-series. Each scan was standardized ROI by ROI and linearly resampled to 100 time points. Both models used the same matched cohort and evaluation split as the project's main comparison: 814 non-NYU participants for five-fold site-grouped development and 175 NYU participants for the separate test.

| Model | Mean CV training accuracy | Mean site-validation accuracy | NYU test accuracy | NYU balanced accuracy | NYU AUC | Final-fit training accuracy |
|---|---:|---:|---:|---:|---:|---:|
| 1D-CNN | 100.0% | 56.6% ± 1.3% | 65.1% | 65.3% | 0.721 | 100.0% |
| GC-GRU | 52.6% | 48.7% ± 3.3% | 53.7% | 50.2% | 0.497 | 50.9% |

These are initial fixed 12-epoch runs, not optimized final candidates. The 1D-CNN fits its training data perfectly but generalizes less well to validation and NYU, indicating overfitting. GC-GRU performed close to chance in this setup. Neither outperformed the selected fMRI RBF-SVM on the NYU holdout.

## Files

- `outer_fold_metrics.csv`: training and validation scores for each of five site-grouped folds.
- `nyu_test_metrics.csv`: test classification metrics and confusion counts for NYU.
- `nyu_test_predictions.csv`: true labels, model scores, and predictions for each NYU participant.
- `model_summary.csv`: concise averaged comparison.
- `protocol.json`: data and training settings.
- Model weights: `models/timeseries_1d_cnn.pt` and `models/timeseries_gc_gru.pt`.
- Figures and class reports: `../all_models_visualization/07_timeseries_deep_models/` and the combined comparison of the selected SVM plus eight alternatives in `../all_models_visualization/08_main_comparison_nine_models/`.
- Example input signal plots: `signal_visualization/sample_three_roi_signals.png` and `signal_visualization/sample_all_200_roi_heatmap.png`.

To recreate them, run `python codes/train_timeseries_deep_models.py` from the project root. It uses `data/timeseries_cc200_989/` by default; `--timeseries-dir` can override that location.
