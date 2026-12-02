# Data

- `phenotypic.csv`: ABIDE PCP phenotype table used to label participants.
- `sample_timeseries/NYU_0050952_rois_cc200.1D`: one processed 200-ROI sample used by the local GUI example button.
- `timeseries_cc200_989/`: filtered CPAC CC200 time-series for the 989 participants in the matched fMRI/T1 cohort; `subjects_manifest.csv` maps files to site and ASD/TD label. This ABIDE participant-level folder is excluded from Git by `.gitignore`.
- The larger generated feature matrices and participant QC lists are in `../outputs/data/`.
- Raw MRI scans and the larger 1,035-file source download are not copied into this project folder.
