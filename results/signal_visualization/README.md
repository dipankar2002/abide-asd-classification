# Time-series signal visualization

The PCP `.1D` file stores 200 CC200 ROI signals over scan time (rows are time points, columns are ROIs). The figures use the included sample NYU_0050952 (176 volumes). Each ROI is z-scored across its own time points only for display, so the plot shows signal variation rather than original BOLD units. The three traces use ROI indices 1, 100, and 200; these are atlas indices, not anatomical names. The heatmap includes all 200 ROI signals.

- `sample_three_roi_signals.png`: three ROI signals plotted across time.
- `sample_all_200_roi_heatmap.png`: all ROI signals for one participant.
- `sample_metadata.json`: sample and plotting details.

This is an input visualization, not a prediction explanation or evidence that those three ROIs drove a classifier decision.
