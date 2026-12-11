#!/usr/bin/env python3
"""Prepare the independent Darcy manuscript inference case (variance 4, r=5)."""
import argparse
import csv
from pathlib import Path

from darcy_preparation import assemble, diagnostics, make_case, setup, stage_parallel


ROOT = Path(__file__).resolve().parent
CASE = "var_4_r5"
N_FULL = 100
N_SMOKE = 8
SEED_FULL = 20261122
SEED_SMOKE = 20261123
EXPECTED_TRAINING = {
    f"var_{var}_r{r}": n
    for var, n in (("0p25", 1000), ("1", 2000), ("2", 3000), ("3", 4000))
    for r in (2, 4, 8)
}


def checked_training_seeds(path):
    """Count the original groups and collect seeds from every original split."""
    counts = dict.fromkeys(EXPECTED_TRAINING, 0)
    seeds = set()
    ids = set()
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            case, id_ = row["case"], int(row["id"])
            if case not in counts or row["split"] not in ("train", "validation", "test"):
                raise ValueError(f"Expected the original 12-group splits, found {case} / {row['split']}.")
            if (case, id_) in ids:
                raise ValueError(f"Duplicated realization {case} / {id_} in the original splits.")
            ids.add((case, id_))
            counts[case] += 1
            seeds.add(int(row["gstools_seed"]))
    if counts != EXPECTED_TRAINING or len(seeds) != sum(counts.values()):
        raise ValueError("The original Splits.csv must contain 30,000 distinct seeds across the 12 groups.")
    return seeds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("generate", "diagnostics", "solve", "assemble", "all"),
                   default="all", help="Default: generate, check, solve and build the initial channels.")
    p.add_argument("--training-data", type=Path, default=ROOT.parent / "Manuscript_Data",
                   help="Read Splits.csv from this folder to verify that no seeds are reused.")
    p.add_argument("--output", type=Path, help="Override the exploratory data directory.")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke-test", action="store_true",
                   help="Run 8 separate realizations, with seeds distinct from the full run.")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be at least 1.")

    args.correlation_length = 2.0
    args.seed = SEED_SMOKE if args.smoke_test else SEED_FULL
    case = make_case(13, 4.0, 5, N_SMOKE if args.smoke_test else N_FULL, args, inference=True)
    other = argparse.Namespace(seed=SEED_FULL if args.smoke_test else SEED_SMOKE,
                               correlation_length=2., smoke_test=not args.smoke_test)
    other_seeds = set(make_case(13, 4.0, 5, N_FULL if args.smoke_test else N_SMOKE,
                               other, inference=True)["seeds"])
    seeds = set(case["seeds"])
    if len(seeds) != case["n"] or seeds & other_seeds:
        raise ValueError("Inference seeds are repeated or overlap the smoke/full companion run.")
    training_splits = args.training_data.expanduser().resolve() / "Splits.csv"
    if seeds & checked_training_seeds(training_splits):
        raise ValueError("Some inference seeds coincide with the original 12-group experiment.")

    root = args.output.resolve() if args.output else ROOT / ("Smoke_Inference_Data" if args.smoke_test else "Inference_Data")
    setup(root, [case], args)
    folder = root / CASE
    if args.stage in ("generate", "all"):
        stage_parallel(folder, case, "generate", args.workers)
    if args.stage in ("generate", "diagnostics", "all"):
        diagnostics(root, [case])
    if args.stage in ("solve", "all"):
        stage_parallel(folder, case, "solve", args.workers)
    if args.stage in ("assemble", "all"):
        assemble(folder, case)
    print(f"Finished {args.stage}: {root}", flush=True)


if __name__ == "__main__":
    main()
