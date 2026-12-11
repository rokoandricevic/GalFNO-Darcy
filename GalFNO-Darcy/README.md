# GalFNO Darcy reproducibility package

**Geometry-Adaptive Learning Fourier Neural Operator for Darcy Flow in Heterogeneous Porous Media**  
Hrvoje Gotovac and Roko Andričević

The package covers the manuscript's twelve-group Darcy study. Experiment A is the independent 100-field variance-4, \(r=5\) test. Experiment B is the 20-pair **fixed-domain** refinement, from \(r=4\) to \(r=8\) at variance 2. Some reused scripts call its coarse control “C”; the legacy enlarged-domain label “B” in those modules is not the manuscript's Experiment B.

## Start here

Use Python 3.11 or 3.12. On macOS or Linux, open a terminal in the extracted folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-archive.txt
bash reproduce.sh verify
bash reproduce.sh archive
```

This checks the numerical archive and redraws Figures 3–5, 9, 11–12, and S2 in `results/Archive_Redrawn/`. It does not train a model, solve Darcy flow, or fetch anything. The original paper panels are in `archive/figures/`, separate from the redraws. ID 97 is present in all original numerical data; only the main Figure 5 display omits it. The exact numerical archive and the original figure exports are the references for comparison.

For a small end-to-end check, install the remaining dependencies (use the PyTorch build for your platform if you already have one):

```bash
python -m pip install -r requirements-workflow.txt "torch>=2.6"
bash reproduce.sh smoke
```

The smoke route uses real GSTools fields, FiPy reference solves and GalFNO training on eight fields per group, with two data epochs, one geometry refresh and one physics-loss epoch. Its outputs under `results/Smoke_Run/` are examples, not manuscript accuracy estimates. The bundled wavelet and two-edge tracer sources come from the earlier model code; the tracer has a grid adapter for these runnable examples. The original checkpoint commands use their companion modules from the original run folder instead.

## Model and data download

The original checkpoint, saved geometry and prepared data are distributed separately.
The archive DOI will be added here when the Darcy deposit is ready. It contains two
downloads:

- `GalFNO_Darcy_Model_239_with_Geometry_150.zip` (extracts to `Model_239/`).
- `GalFNO_Darcy_Manuscript_Data.zip` (extracts to `Manuscript_Data/`).

For the commands below, extract `Model_239/` at the repository root or set
`GALFNO_RUN` to its absolute path. Set `GALFNO_DATA` to the absolute path of
the extracted `Manuscript_Data/`, or place it under `results/` (the default).
The archive checks and figure redraws in **Start here** require neither download.

## Recompute from the original model and data

Extract the original model archive as `Model_239/`, or point to the existing completed run. The scripts use the archived trainer's source, wavelet and grid-aware tracer. They verify the SHA-256 of `Model_best.pth`. The paper's original runs used epoch **239** and, where called for, **saved geometry at epoch 150**. Retraining fits a new model; accelerator and dependency differences can change the selected epoch and metrics.

```bash
export GALFNO_RUN="/path/to/the/original/Joint_20261118_191640"
export GALFNO_DATA="/path/to/Manuscript_Data"
bash reproduce.sh checkpoint

# If you do not already have the original prepared array layout:
# set GALFNO_DATA to a new directory, then run:
# bash reproduce.sh training-data
```

`training-data` regenerates the 30,000 original fields, the FiPy reference solutions, and the eight input channels from seeded settings. The split checksum is verified against the original. The full prepared data arrays occupy about **11 GiB**, and the geometry stored for one epoch about **2.75 GiB**. A full retrain is substantially more expensive than the smoke run and can temporarily retain several geometry checkpoints. Use the original arrays where available for direct numerical comparison; identical seeds alone do not guarantee identical floating-point results across platforms and library versions.

| Command | Results | Original assets needed |
| --- | --- | --- |
| `bash reproduce.sh exploratory` | 0–3 updates on the original exploratory 100-field 4/5 cohort (Table S1) | Epoch-239 model and original split CSV. |
| `bash reproduce.sh experiment-a` | Independent 100-field 4/5 confirmation and breakthrough curves (Figure 9) | Epoch-239 model and original split CSV. The exploratory seed list is included for independence checks. |
| `bash reproduce.sh experiment-b` | Original-grid control plus 20 paired refinements, breakthrough curves and matched streamlines (Figures 10a and S1) | Epoch-239 model, original split CSV and prepared `var_2_r4/`. The fine-grid samples are checked against the original coarse conductivity fields before inference. |
| `bash reproduce.sh independent` | Independent 240-field update study (Table 5B and Table S2) | Epoch-239 model and original split CSV. |
| `bash reproduce.sh holdout` | Signed metrics for Table 4 and transport panels in Figures 7–8 | Epoch-239 model, `Geometry_150/`, `Test_Metrics.csv` and the full prepared data. |
| `bash reproduce.sh channels` | All-field geometry comparisons (Figure 11), plus the 240-field retrace and masking studies (Table 5A and Figure 12) | Same assets as `holdout`. |
| `bash reproduce.sh signed` | Signed discharge diagnostics for Figure 10b | Completed Experiment A and B reruns. |
| `bash reproduce.sh train` | A new model fitted on the original twelve groups | Full prepared data; uses the original trainer modules if the verified run is supplied. |

For commands that need only the split CSV, create a small data directory with `archive/data/Manuscript_Splits.csv` copied as `Splits.csv`. The wrappers write to `results/` by default. Some analysis stages require a new output directory when rerun; set `GALFNO_OUTPUT` to an absolute path for a separate attempt. `GALFNO_WORKERS` controls parallel workers. Set `GALFNO_DEVICE=mps` or `cuda` if supported by your PyTorch installation; CPU is the default.

Figures 3–5 and 9 in `archive/figures/` are the paper exports; the corresponding redraws use the included values. The Experiment A recomputation also writes per-field curves and plots using the native tracking time; the archived Figure 9 redraw converts to the manuscript's \(\tau=tU/\lambda\). Figure 6's published composite and its source pair are included. To compute the same comparison from the field arrays, use:

```bash
python workflow/plots/plot_darcy_result_panel.py raw "$GALFNO_RUN" "$GALFNO_DATA" \
  --group var_2_r4 --id 2757 --output results/Fig06_From_Arrays.pdf
```

## Source and release files

- `archive/data/`: original and independent cohort manifests; available numerical inputs or summaries for Tables 4–5 and Figures 3–5 and 9–12. Headers distinguish per-field relative errors from group RMS errors. The exposure of identifiers is limited to synthetic conductivity realizations and seeds.
- `training/`: seeded dataset generation and FiPy solver, manuscript trainer, smoke trainer, and bundled wavelet/tracer modules.
- `workflow/`: original analysis routes, grouped by experiment. Use the commands above to avoid legacy defaults for exploratory studies.
- `manuscript/`: the [manuscript PDF](manuscript/GalFNO_Darcy_Manuscript.pdf).
- `supplement/`: the [Supplement PDF](supplement/GalFNO_Darcy_Supplement.pdf), numerical inputs and scripts for regenerating the figure and tables.
- `RELEASE.md`: how to assemble the original model archive and what to deposit separately.

The source package does not contain the original epoch-239 weights, stored epoch-150 arrays, or full prepared training arrays. See `RELEASE.md` before depositing the package.
