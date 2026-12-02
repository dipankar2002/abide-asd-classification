# Point 5: Classification report

`classification_reports_nine_models.csv` gives the nine model configurations’ NYU test accuracy, balanced accuracy, AUC, precision, recall/sensitivity, specificity, and F1, plus the mean site-grouped CV training and validation accuracy. `five_fold_training_validation_scores.csv` gives the training and validation accuracy for each of the five site-grouped folds.

For the selected SVM, the CV mean training accuracy is 90.6%; the final refit training score is 100% when evaluated on its own 814 training participants. These are different quantities, so the fold table is the cross-validation training score and the separate final-fit graph in point 6 shows the 100% resubstitution result.
