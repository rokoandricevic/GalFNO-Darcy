#!/usr/bin/env bash
# Commands are scoped to one calculation and keep published inputs read-only.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
py="${PYTHON:-python3}"
cfg="${GALFNO_OUTPUT:-$root/results}"
data="${GALFNO_DATA:-$cfg/Manuscript_Data}"
run="${GALFNO_RUN:-$root/Model_239}"
workers="${GALFNO_WORKERS:-4}"
device="${GALFNO_DEVICE:-cpu}"
coarse="$cfg/Experiment_B_Coarse_Control"
a="$cfg/Experiment_A"
b="$cfg/Experiment_B"
prior="$cfg/Exploratory_4_5"
if [[ "$device" == auto ]]; then plot_device=cpu; else plot_device="$device"; fi
# Use the shipped exploratory seed manifest for Experiment A independence checks
# even when the 100 exploratory fields have not yet been regenerated.
seed_index="$cfg/_exploratory_seed_index"
work="$root/workflow"
prep="$root/training/prepare_darcy_manuscript.py"
ind="$work/Darcy_Generalization_Experiments"
ref="$work/Darcy_Same_Domain_Refinement"
ex="$work/GalFNO_Darcy_Manuscript_Inference"
plots="$work/plots"

usage() {
    cat <<'TXT'
Usage: bash reproduce.sh COMMAND

  verify        Check the numerical archive (NumPy only)
  archive       Verify and redraw selected figures from archived values
  smoke         Generate 96 fields, solve with FiPy, and train 3 epochs on CPU
  training-data Regenerate the 30,000 original fields, references, and inputs
  train         Fit a new 200+40 epoch model; writes results/Retrained
  checkpoint    Verify the original checkpoint at GALFNO_RUN
  exploratory   Regenerate the 100-field 4/5 exploratory update sweep (Table S1)
  experiment-a  Rerun the separate 100-field 4/5 experiment
  experiment-b  Rerun the 20-pair fixed-domain mesh refinement and streamlines
  independent   Rerun the separate 240-field, 12-group test (Table 5B/Table S2)
  holdout       Regenerate original holdout signed metrics and Figures 7–8
  channels      Re-evaluate the all-field geometry and 240-field masking studies
  signed        Regenerate the signed flux panel after Experiments A and B

Set GALFNO_RUN, GALFNO_DATA, GALFNO_OUTPUT, GALFNO_WORKERS, GALFNO_DEVICE,
or PYTHON to override defaults. See README.md for original inputs and outputs.
TXT
}

verify_run() {
    "$py" "$root/tools/release_inputs.py" --run "$run" "$@"
}
verify_split() {
    "$py" "$root/tools/release_inputs.py" --data "$data"
}
run_a() {
    verify_run
    verify_split
    mkdir -p "$seed_index"
    cp "$root/archive/data/Exploratory_4_5_Splits.csv" "$seed_index/Splits.csv"
    "$py" "$ind/prepare_experiments.py" --experiment A --training-data "$data" \
      --prior-data "$seed_index" --output "$a/Data" --workers "$workers"
    cmp "$a/Data/Splits.csv" "$root/archive/data/Experiment_A_Splits.csv"
    "$py" "$ind/run_experiment.py" --experiment A --run "$run" --dataset "$a/Data" \
      --training-data "$data" --prior-data "$seed_index" --output "$a/Predictions" \
      --workers "$workers" --device "$device" --batch 4
    "$py" "$ind/plot_experiment.py" --experiment A --dataset "$a/Data" \
      --training-data "$data" --results "$a/Predictions" --output "$a/Figures"
}
run_b() {
    verify_run
    verify_split
    "$py" "$ind/run_experiment.py" --experiment C --run "$run" --dataset "$data" \
      --training-data "$data" --output "$coarse/Predictions" \
      --workers "$workers" --device "$device" --batch 4
    "$py" "$ref/run_experiment_b.py" --training-data "$data" --control "$coarse" \
      --run "$run" --output "$b" --workers "$workers" --device "$device" --streamlines
}

case "${1:---help}" in
    -h|--help|help) usage ;;
    verify) "$py" "$root/tools/archive_results.py" ;;
    archive) "$py" "$root/tools/archive_results.py" --output "$cfg/Archive_Redrawn" ;;
    smoke)
      "$py" "$prep" --output "$cfg/Smoke_Data" --smoke-test --workers "$workers"
      "$py" "$root/training/train_darcy_manuscript_demo.py" --smoke-test \
        --dataset "$cfg/Smoke_Data" --output "$cfg/Smoke_Run" --device cpu --workers "$workers" ;;
    training-data)
      "$py" "$prep" --output "$data" --seed 20261118 --correlation-length 2 --workers "$workers"
      "$py" "$root/tools/release_inputs.py" --data "$data" --full-data ;;
    train)
      "$py" "$root/tools/release_inputs.py" --data "$data" --full-data
      trainer="$root/training/train_darcy_manuscript.py"
      if [[ -f "$run/Model_best.pth" ]]; then
        verify_run
        trainer="$run/train_darcy_manuscript.py"
      else
        printf '%s\n' 'Training a new model with the bundled earlier wavelet/tracer sources and grid adapter.'
      fi
      "$py" "$trainer" --dataset "$data" --output "$cfg/Retrained" \
        --device "$device" --workers "$workers" --batch 10 ;;
    checkpoint) verify_run ;;
    exploratory)
      verify_run
      verify_split
      "$py" "$ex/prepare_darcy_inference.py" --training-data "$data" --output "$prior/Data" --workers "$workers"
      cmp "$prior/Data/Splits.csv" "$root/archive/data/Exploratory_4_5_Splits.csv"
      "$py" "$ex/run_darcy_retrace_sweep.py" --dataset "$prior/Data" --run "$run" \
        --output "$prior/Predictions" --workers "$workers" --device "$device" ;;
    experiment-a) run_a ;;
    experiment-b) run_b ;;
    independent)
      verify_run
      verify_split
      "$py" "$work/Darcy_Independent_Test/test_darcy_independent.py" --training-data "$data" \
        --run "$run" --output "$cfg/Independent_240" --workers "$workers" --device "$device" ;;
    holdout)
      verify_run --geometry
      "$py" "$root/tools/release_inputs.py" --data "$data" --full-data
      "$py" "$plots/analyse_darcy_signed_head.py" "$run" "$data" --device "$plot_device" \
        --output "$cfg/Original_Holdout"
      "$py" "$plots/plot_darcy_transport.py" "$run" "$data" --plots manuscript --no-iqr \
        --paths var_1_r2:649 var_2_r2:927 var_3_r8:3356 --workers "$workers" \
        --device "$plot_device" --output "$cfg/Transport" ;;
    channels)
      verify_run --geometry
      verify_split
      "$py" "$plots/analyse_darcy_channels.py" "$run" "$data" --study geometry --method mean \
        --per-group 100 --cohort all --device "$plot_device" --output "$cfg/Geometry_All"
      "$py" "$plots/analyse_darcy_channels.py" "$run" "$data" --study retraces --method mean \
        --per-group 20 --seed 2701 --retraces 2 --cohort all --device "$plot_device" \
        --workers "$workers" --output "$cfg/Channels_240" ;;
    signed)
      verify_run
      "$py" "$ref/analyse_signed_flux.py" --experiment-a "$a" --experiment-b "$b" \
        --training-data "$data" --control "$coarse" --run "$run" --output "$cfg/Signed_Flux" ;;
    *) usage >&2; exit 2 ;;
esac
