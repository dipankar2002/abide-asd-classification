# Autoencoder hybrid experiment

This experiment adds an unsupervised autoencoder before an RBF-SVM and before a population GCN. It uses the same matched fMRI/T1 cohort as the current comparison: 814 non-NYU participants for model development and 175 NYU participants held out for final scoring. NYU labels are not used to train or choose settings.

## Validation designs

- Site-grouped five-fold cross-validation (the current validation protocol).
- Leave-one-site-out validation (each non-NYU acquisition site is held out in turn).
- Stratified random 80:20 participant split (included as a comparison; train and validation can contain participants from the same site).

## Feature/model pipeline

The 19,900 CC200 connectivity edges are transformed with tanh. Within each training split, the 2,000 highest-variance edges are selected and standardized. An MLP autoencoder compresses these to 64 latent features. One classifier is an RBF-SVM (C=1); the other is the population GCN using acquisition site to build its graph. The autoencoder and edge selection are refit inside each split using training participants only.

The GCN is transductive: validation/test participants' feature vectors and site labels are present as unlabeled graph nodes during prediction. Their diagnostic labels do not enter model fitting.

## Files

- `validation_summary.csv`: mean training/validation metrics for each model and validation design.
- `validation_fold_metrics.csv`: each fold's metrics.
- `validation_predictions.csv`: participant-level validation predictions.
- `nyu_test_metrics.csv` and `nyu_test_predictions.csv`: held-out NYU results.
- `protocol.json`: machine-readable experiment definition and caveats.
- `models/autoencoder_hybrids/`: fitted final-model artifacts.

Random-split validation is usually easier than site-held-out validation and should not be presented as evidence of cross-site generalization. NYU has appeared in prior project analyses; although it is held out within this experiment, it is not globally untouched across the entire project history.
