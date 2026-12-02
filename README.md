# ABIDE ASD/TD Classification Project

This project builds and evaluates machine-learning models that distinguish ASD and typically developing (TD) participants using ABIDE resting-state fMRI connectivity, with an optional FreeSurfer T1 feature set. It also includes a local webpage for trying a compatible processed fMRI time series.

**This is a college research prototype, not a medical device or diagnostic tool.** The GUI percentages are model estimates, not an individual's clinical probability.

## What is included

- `codes/`: project scripts and dependency lists.
- `data/`: phenotype table, one GUI sample, and the filtered 989-participant CC200 time-series cohort. ABIDE-derived files are excluded from Git by `.gitignore`.
- `models/`: locally saved model artifacts. Model binaries are excluded from Git; obtain them through an approved file-sharing method or retrain them.
- `outputs/data/`: processed fMRI and T1 feature datasets used by the current analyses. These files are excluded from Git.
- `outputs/results/`: aggregate metrics, validation summaries, plots, and experiment reports. Participant-level prediction files are excluded from Git.
- `outputs/mentor_figures/`: aggregate presentation figures.

## 1. Set up a new computer

Use Python 3.12 (or a compatible Python version supported by the pinned demo dependencies). From the project root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

For the upload GUI only, install its pinned dependencies:

```bash
python -m pip install -r codes/requirements_gui.txt
```

For the full analysis scripts, install the project dependencies:

```bash
python -m pip install -r codes/requirements.txt
```

The GCN scripts also need PyTorch. Choose the install command for your operating system and CPU/GPU on the [official PyTorch install page](https://pytorch.org/get-started/locally/).

## 2. Get the ABIDE data

The feature datasets in `outputs/data/` are not included in a Git clone. ABIDE access is available through the official [ABIDE I page](https://fcon_1000.projects.nitrc.org/indi/abide/abide_I.html); registration with NITRC/INDI is required. The ABIDE terms specify non-commercial research use and request appropriate dataset and funding acknowledgements. See the [PCP download page](https://preprocessed-connectomes-project.org/abide/download.html) for the preprocessed derivatives used by this project.

Do not commit participant-level ABIDE files, phenotype records, ROI time series, processed feature matrices, or per-participant predictions. The repository `.gitignore` excludes these by default. Keep these files locally or share them through a method approved for your team and the data terms.

### Build the resting-state fMRI feature dataset

The downloader gets CPAC, filtered, no-global-signal-regression CC200 ROI time series and writes them under `data/timeseries/`. The matched 989 files currently used by the fMRI/T1 experiments are organized in `data/timeseries_cc200_989/`:

```bash
python codes/download_pcp_timeseries.py
python codes/build_fmri_dataset.py
```

The feature dataset and QC table are written to `outputs/data/cc200_fmri/`. Downloading the full cohort takes time and disk space.

### Build the T1 feature dataset

The T1 builder needs FreeSurfer statistics for the ABIDE subjects. Prepare a `SUBJECTS_DIR` containing each participant's FreeSurfer `stats` files, then run:

```bash
python codes/build_t1_features.py \
  --subjects-dir /path/to/freesurfer_stats \
  --feature-set dong_hbm \
  --out-dir outputs/data/cc200_t1
```

The `dong_hbm` feature set produces the 1,417 regional T1 features used in the fMRI+T1 analyses. If your FreeSurfer directory is incomplete, the builder will report which subjects lack required files.

### Optional: save a matched combined dataset

The model scripts match fMRI and T1 participants internally. To also write matched datasets for inspection:

```bash
python codes/build_multimodal_dataset.py \
  --rest outputs/data/cc200_fmri/dataset.npz \
  --t1 outputs/data/cc200_t1/dataset.npz \
  --out-dir outputs/data/cc200_fusion
```

## 3. Run model training and evaluation

Run commands from the project root. All generated result files go under `outputs/results/`.

### Compare and tune the main model families

```bash
python codes/tune_classifiers_site_cv.py
python codes/tune_population_gcn_site_cv.py
```

These scripts perform nested, site-grouped validation on non-NYU participants and save aggregate summaries in `outputs/results/model_tuning/`.

### Run the regularization comparison

```bash
python codes/regularize_final_models.py
```

This compares more strongly regularized SVM and population-GCN settings. It uses development-site validation to select settings; NYU is scored after selection. It also saves fitted artifacts in `models/`.

### Run the overfitting-focused experiment

```bash
python codes/reduce_overfitting.py
python codes/test_compact_models.py
```

The first command compares compact settings using non-NYU site-grouped folds only. The second freezes settings based on non-NYU folds, fits on the non-NYU cohort, and scores the NYU set. NYU has appeared in earlier project analyses, so do not describe it as an untouched test across the project's full history.

Results and protocol notes are saved under `outputs/results/overfit_reduction/`.

## 4. Train and open the local prediction webpage

The GUI requires both feature datasets to train its demo model. From the project root:

```bash
python codes/train_demo_model.py
python codes/local_prediction_gui.py
```

Open `http://127.0.0.1:8765` in a browser. The app accepts a preprocessed `.1D`, `.txt`, or `.csv` file with **200 CC200 ROI columns** and time points in rows. It does not process raw `.nii`/`.nii.gz` MRI scans or T1 images.

The bundled sample time series and saved demo model are excluded from Git. To use them after cloning, obtain them through an approved team-sharing method or train the demo model from the required datasets. The sample button in the webpage needs the sample `.1D` file in `data/sample_timeseries/`.

## 5. Read the results

- `outputs/results/primary_nyu_holdout/`: reference NYU holdout results and confusion-matrix counts.
- `outputs/results/model_tuning/`: nested site-validation and model comparison summaries.
- `outputs/results/regularization/`: regularization search results.
- `outputs/results/site_generalization/` and `site_weighting/`: site-aware SVM experiments.
- `outputs/results/overfit_reduction/`: compact-model validation and NYU results.
- `outputs/results/gui_demo/`: GUI model evaluation summary.
- `outputs/mentor_figures/`: aggregate figures suitable for a presentation.

The primary reference fMRI RBF-SVM scored 76.6% accuracy on the 175-person NYU set, while its site-grouped validation accuracy was about 63.7%. The training–validation gap is the overfitting warning; the NYU score is a separate test result. The compact settings narrowed the gap but lowered validation and NYU accuracy. Report the evaluation setup with every score.

## Uploading the source project to GitHub

This folder is not currently initialized as a Git repository. The `.gitignore` is set up to keep ABIDE-derived participant files, model binaries, and per-participant predictions out of commits. Before pushing, initialize Git and inspect exactly what will be committed:

```bash
git init
git add README.md .gitignore codes data models outputs
git status --short
```

If `git status` lists `phenotypic.csv`, `.1D`, `.npz`, `.joblib`, `.pt`, or participant prediction files, stop and adjust the ignore rules before committing. The source code and aggregate reports can be versioned; the excluded data and model files must be supplied separately under the applicable data terms. Decide and add a license for the project code before inviting reuse.

## Data citation and use

Please cite the ABIDE consortium and the exact ABIDE/PCP derivatives used in your analysis. A primary ABIDE I reference is Di Martino et al., “The Autism Brain Imaging Data Exchange: towards a large-scale evaluation of the intrinsic brain architecture in autism,” *Molecular Psychiatry* 19, 659–667 (2014), [doi:10.1038/mp.2013.78](https://doi.org/10.1038/mp.2013.78). ABIDE's official agreement limits use to non-commercial research and asks users to specify the datasets analyzed and acknowledge funding. Follow those terms when sharing derived materials.
