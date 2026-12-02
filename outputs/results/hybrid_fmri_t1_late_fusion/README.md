# fMRI + T1 late-fusion trial

Independent fMRI and T1 RBF-SVMs were trained on the matched cohort (814 non-NYU development participants, 175 NYU test participants). Their decision scores were standardized by their development out-of-fold spread and combined. The selected fMRI/T1 weights were **0.80/0.20**.

The component pipelines and model settings are in `protocol.json`; fold scores, candidate weights, NYU metrics, predictions and plots are saved here. The blend weight was selected on pooled development OOF scores, so the development OOF score is optimistic. NYU was not used to select the weight in this run, though NYU has been used in previous project work.
