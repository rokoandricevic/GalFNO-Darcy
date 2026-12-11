# Validation record for this package

- Verified the reconstructed original training and independent Experiment A split files against the split checksums in the saved run outputs. Also checked that the exploratory and independent seed cohorts do not overlap each other or the 30,000 original fields.
- Recomputed the pooled and group held-out RMS errors with all 1,200 fields. Verified the numerical summaries for the exploratory update sweep, the independent 240-field test, and the 20 Experiment B refinement pairs. Verified Experiment A's maximum difference between mean breakthrough curves (1.1786 percentage points).
- Redrew the seven archive panels using the shipped numerical data.
- Exercised generation, FiPy reference solves and input assembly for 96 fields on the twelve-group smoke dataset, then completed two data epochs, one geometry refresh, one physics epoch, and a 24-field held-out evaluation on Linux CPU. Python 3.12.16; GSTools 1.7.0; FiPy 4.0.3; PyTorch 2.6.0 CPU.
- Verified that the checkpoint preflight rejects a local test fixture whose SHA-256 differs from the published checkpoint.
- Full model-based reruns were not executed here: the original epoch-239 binary and complete epoch-150/data arrays were not in the working files.
