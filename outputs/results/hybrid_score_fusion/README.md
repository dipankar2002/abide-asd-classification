# Linear + RBF SVM score-fusion trial

This trial combines the decision margins of the saved Linear SVM and RBF SVM using standardized margins. The RBF weight selected from the development out-of-fold predictions was **0.00**; the linear weight was **1.00**.

The matched development OOF set contains 814 participants; NYU test contains 175. The saved component models in the source experiment were fitted on 821 non-NYU participants, so this trial is not exactly the same development cohort as the 814-person multimodal comparison. The OOF ensemble score was used to pick the blend weight, so its development score is exploratory and optimistic. NYU labels were not used to choose the blend weight in this run, though NYU has appeared in earlier project evaluations.

See `summary_metrics.csv`, `development_oof_blend_weight_comparison.csv`, `nyu_test_predictions.csv`, `nyu_confusion_matrix.png`, `nyu_roc_curves.png`, and `protocol.json`. This score-fusion trial uses existing saved component outputs; it does not create a standalone retrainable model checkpoint.
