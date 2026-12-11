#!/usr/bin/env python3
"""Independent GalFNO test on 20 new realizations per original conductivity group."""

from __future__ import annotations

# This helper sets BLAS and FiPy solver options before importing NumPy.
import darcy_preparation as prep

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np


VARIANCES = (0.25, 1.0, 2.0, 3.0)
RESOLUTIONS = (2, 4, 8)
GRID = (64, 128)  # y, x
N_FULL = 20
EPOCH = 239
MASTER_SEED = 20261201
EXPECTED_CHECKPOINT = "861840151923e6e60d9b996d7b60488c6d57fde6676164f9c497d0952b0e48d6"
METRICS = ("head_relative_rms_pct", "qx_interior_relative_rms_pct", "qy_interior_relative_rms_pct")
STAGES = ("Straight paths (no updates)", "After one geometry update", "After two geometry updates")
ARCHIVE = Path("GalFNO_Darcy_Manuscript_Trainer/Runs/Joint_20261118_191640")
CUTOFF = 1e-12


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path, headers, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as file:
        w = csv.writer(file)
        w.writerow(headers)
        w.writerows(rows)
    tmp.replace(path)


def training_seeds(data, run):
    original = data / "Splits.csv"
    split_hash = sha(original)
    if sha(run / "Dataset_Splits.csv") != split_hash:
        raise ValueError("Manuscript_Data/Splits.csv does not match the archive's Dataset_Splits.csv.")
    rows = read_csv(original)
    counts, ids, seeds = Counter(), set(), set()
    for row in rows:
        case, split, id_, seed = row["case"], row["split"], int(row["id"]), int(row["gstools_seed"])
        if split not in ("train", "validation", "test") or (case, id_) in ids or seed in seeds:
            raise ValueError("Unexpected split or duplicated ID/seed in the original dataset.")
        ids.add((case, id_))
        seeds.add(seed)
        counts[case, split] += 1
    expected = Counter()
    for var, n in zip(VARIANCES, (1000, 2000, 3000, 4000)):
        for r in RESOLUTIONS:
            case = f"var_{var:g}_r{r}".replace(".", "p")
            expected.update({(case, "train"): n-200, (case, "validation"): 100, (case, "test"): 100})
    if counts != expected or len(seeds) != 30000:
        raise ValueError("Expected the original 12-group dataset with 30,000 fields.")
    return seeds, split_hash


def design(original_seeds, smoke):
    # Separate seed streams for smoke tests and production. Resolve seed collisions
    # using the original split only, before generating conductivity or predictions.
    seed = MASTER_SEED + (1000 if smoke else 0)
    n = 1 if smoke else N_FULL
    while True:
        args = SimpleNamespace(seed=seed, correlation_length=2.0, smoke_test=smoke)
        cases = [prep.make_case(101+3*i+j, var, r, n, args, inference=True, grid=GRID)
                 for i, var in enumerate(VARIANCES) for j, r in enumerate(RESOLUTIONS)]
        values = [s for c in cases for s in c["seeds"]]
        if len(set(values)) == len(values) and not (set(values) & original_seeds):
            break
        seed += 1
    for case in cases:
        case["split_ids"]["independent_test"] = case["split_ids"].pop("inference")
    return cases, args


def checkpoint_metadata(run):
    model_path = run / "Model_best.pth"
    checkpoint_hash = sha(model_path)
    if checkpoint_hash != EXPECTED_CHECKPOINT:
        raise ValueError("Use the original epoch-239 Model_best.pth from Joint_20261118_191640.")
    summary = read(run / "Summary.json")
    if (summary["epoch"], summary["geometry_epoch"], summary["stage"]) != (239, 150, "physics"):
        raise ValueError("The training summary does not match epoch 239 and its saved scaling.")
    for name in ("train_darcy_manuscript.py", "hrvoje_wavelet.py", "tube_faces.py"):
        if not (run / name).is_file():
            raise FileNotFoundError(f"Missing archived code: {run/name}")
    return model_path, checkpoint_hash


def load_model(run, path, torch, device):
    sys.path.insert(0, str(run))
    import train_darcy_manuscript as trainer

    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck["epoch"], ck["geometry_epoch"], ck["stage"]) != (239, 150, "physics"):
        raise ValueError("The checkpoint does not match epoch 239 and its saved scaling.")
    net = trainer.GalFNO()
    net.load_state_dict(ck["state"], strict=True)
    if not (torch.isfinite(net.mu).all() and torch.isfinite(net.sd).all() and (net.sd > 0).all()):
        raise ValueError("Invalid training normalization.")
    return trainer, net.eval().requires_grad_(False).to(device)


def relative_errors(prediction, reference, u):
    """Percentage L2 error for each realization, at grid cells or interior faces."""
    pred = (prediction[0], prediction[1][:, :, 1:-1], prediction[2][:, 1:-1, :])
    ref = (reference[0], reference[1][:, :, 1:-1] / u, reference[2][:, 1:-1, :] / u)
    result = []
    for p, r in zip(pred, ref):
        r = np.asarray(r, dtype=np.float64)
        pr = np.asarray(p, dtype=np.float64)
        num = np.linalg.norm((pr - r).reshape(len(r), -1), axis=1)
        den = np.linalg.norm(r.reshape(len(r), -1), axis=1).clip(min=CUTOFF)
        result.append(100 * num / den)
    return np.column_stack(result)


def run_case(folder, case, trainer, net, torch, device, pool, batch):
    n = case["n"]
    ny, nx = case["grid_ny_nx"]
    shapes = prep.array_shapes((ny, nx))
    inputs = prep.open_array(folder, "Inputs", case)
    results = [tuple(np.empty((n, *shapes[k]), np.float32) for k in ("Head", "Qx", "Qy"))
               for _ in STAGES]
    fractions = np.empty((n, 2))
    t_net, t_trace = np.zeros(3), np.zeros(2)

    with torch.inference_mode():
        for start in range(0, n, batch):
            stop = min(start + batch, n)
            x = np.array(inputs[start:stop])
            if not np.isfinite(x).all() or np.any(x[:, 6]):
                raise ValueError("Expected finite straight-path inputs and zero initial transverse slope.")
            for step in range(3):
                t = time.perf_counter()
                values = tuple(a.cpu().numpy() for a in net(torch.from_numpy(x).to(device)))
                t_net[step] += time.perf_counter() - t
                for out, value in zip(results[step], values):
                    if value.shape != out[start:stop].shape or not np.isfinite(value).all():
                        raise ValueError("Unexpected shape or nonfinite model output.")
                    out[start:stop] = value
                if step == 2:
                    break
                jobs = [(case["dx"], case["dy"], y, qx, qy)
                        for y, qx, qy in zip(x[:, 0], values[1], values[2])]
                t = time.perf_counter()
                traces = list(pool.map(trainer.trace_job, jobs) if pool else map(trainer.trace_job, jobs))
                t_trace[step] += time.perf_counter() - t
                geometry = np.stack([g for g, _ in traces])
                frac = np.array([f for _, f in traces])
                if (geometry.shape != (stop-start, 3, ny, nx) or not np.isfinite(geometry).all()
                        or frac.shape != (stop-start,) or not np.all((0 <= frac) & (frac <= 1))):
                    raise ValueError("The archived tracer returned invalid geometry or completion fractions.")
                x[:, 4:7] = geometry
                fractions[start:stop, step] = frac

    # FiPy values enter only here, after the three sets of predictions are complete.
    refs = tuple(prep.open_array(folder, k, case) for k in ("Head", "Qx", "Qy"))
    errors = np.stack([relative_errors(pred, refs, case["U"]) for pred in results])
    if not np.isfinite(errors).all():
        raise ValueError("Nonfinite comparison to FiPy.")
    return errors, fractions, np.r_[t_net, t_trace]


def save_group(path, errors, fractions, timings, case):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, errors=errors, completion=fractions, timings=timings,
                        seeds=np.asarray(case["seeds"], dtype=np.int64))
    tmp.replace(path)


def load_group(path, case):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["seeds"], case["seeds"]):
            raise ValueError(f"{path} does not match the independent seed manifest.")
        err, frac, timings = (data[key] for key in ("errors", "completion", "timings"))
    if (err.shape, frac.shape, timings.shape) != ((3, case["n"], 3), (case["n"], 2), (5,)):
        raise ValueError(f"Invalid shapes in {path}.")
    if not all(np.isfinite(a).all() for a in (err, frac, timings)):
        raise ValueError(f"Nonfinite values in {path}.")
    return err, frac, timings


def rms(a):
    return np.sqrt(np.mean(a ** 2, axis=1))


def finalize(out, cases, measured, configuration):
    errors = np.concatenate([r[0] for r in measured], axis=1)
    pooled = rms(errors)
    n = errors.shape[1]
    expected = len(cases) * (1 if configuration["smoke_test"] else N_FULL)
    if len(cases) != 12 or n != expected:
        raise ValueError("Incomplete independent test cohort.")
    write_csv(out / "Table_Independent.csv", ("geometry", "updates", "n_fields", *METRICS),
              ((label, i, n, *(f"{v:.6f}" for v in pooled[i])) for i, label in enumerate(STAGES)))
    write_csv(out / "Group_Metrics.csv", ("case", "updates", "n_fields", *METRICS),
              ((c["case"], i, c["n"], *rms(m[0])[i])
               for c, m in zip(cases, measured) for i in range(3)))
    write_csv(out / "Stage_Metrics.csv",
              ("case", "id_within_new_group", "gstools_seed", "updates", *METRICS,
               "last_update_completion_fraction"),
              ((c["case"], j+1, seed, i, *e[i, j], f[j, i-1] if i else "")
               for c, (e, f, _) in zip(cases, measured)
               for i in range(3) for j, seed in enumerate(c["seeds"])))
    count_improved = np.sum(errors[2] < errors[0], axis=0).tolist()
    report = {**configuration, "n_fields": n, "n_per_group": cases[0]["n"],
              "metric_order": list(METRICS),
              "stages": [{"label": label, "updates": i, "pooled_relative_rms_pct": pooled[i].tolist()}
                         for i, label in enumerate(STAGES)],
              "fields_with_lower_error_after_two_than_after_zero": count_improved,
              "per_stage_forward_and_update_seconds": np.sum([m[2] for m in measured], axis=0).tolist(),
              "timing_order": ["forward_0", "forward_1", "forward_2", "update_1", "update_2"],
              "data_split_sha256": sha(out / "Data" / "Splits.csv")}
    prep.write_json(out / "Independent_Test_Summary.json", report)
    for label, scores in zip(STAGES, pooled):
        print(f"{label}: head, qx, qy = " + " / ".join(f"{v:.3f}%" for v in scores))
    print(f"Results: {out / 'Table_Independent.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ARCHIVE)
    parser.add_argument("--training-data", type=Path, default=Path("Manuscript_Data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--check-only", action="store_true", help="Check the inputs and seed design without computing fields.")
    parser.add_argument("--smoke-test", action="store_true", help="Run one separate seed per group instead of the full test.")
    a = parser.parse_args()
    if a.workers < 1 or a.batch < 1:
        parser.error("--workers and --batch must be positive.")
    run = a.run.resolve()
    model, checkpoint_hash = checkpoint_metadata(run)
    original, split_hash = training_seeds(a.training_data.resolve(), run)
    cases, design_args = design(original, a.smoke_test)
    print(f"Verified epoch 239 and the original dataset. "
          f"{len(cases)} groups, {cases[0]['n']} new seeds each, no overlap with the original 30,000 fields.", flush=True)
    if a.check_only:
        return

    import torch

    torch.set_num_threads(4)
    device = torch.device(a.device if a.device != "auto" else "mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    trainer, net = load_model(run, model, torch, device)
    out = (a.output or Path("Darcy_Independent_Test_Results" + ("_Smoke" if a.smoke_test else ""))).resolve()
    data = out / "Data"
    config_path = out / "Run_Definition.json"
    configuration = dict(checkpoint_sha256=checkpoint_hash, original_splits_sha256=split_hash,
                         epoch=EPOCH, seed=design_args.seed, device=str(device), batch=a.batch,
                         smoke_test=a.smoke_test, updates=[0, 1, 2], grid_ny_nx=list(GRID),
                         geometry="Straight paths derived from new conductivity; no archived geometry arrays",
                         normalization="Frozen training statistics from checkpoint 239",
                         reference="FiPy; withheld from GalFNO predictions and geometry updates")
    if config_path.is_file():
        if read(config_path) != configuration:
            raise ValueError("This output folder uses a different run configuration. Choose a new --output folder.")
    else:
        out.mkdir(parents=True, exist_ok=False)
        prep.write_json(config_path, configuration)
    prep.setup(data, cases, design_args)
    saved = out / "Group_Results"
    saved.mkdir(exist_ok=True)
    pool_factory = (ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn"))
                    if a.workers > 1 else nullcontext())
    measured = []
    with pool_factory as pool:
        for i, c in enumerate(cases, 1):
            print(f"[{i:2}/12] {c['case']} ({device})", flush=True)
            result_file = saved / f"{c['case']}.npz"
            if result_file.is_file():
                measured.append(load_group(result_file, c))
                print("          already complete", flush=True)
                continue
            folder = data / c["case"]
            for stage in ("generate", "solve"):
                prep.stage_parallel(folder, c, stage, a.workers)
            prep.assemble(folder, c)
            scores = run_case(folder, c, trainer, net, torch, device, pool, a.batch)
            save_group(result_file, *scores, c)
            measured.append(scores)
    finalize(out, cases, measured, configuration)


if __name__ == "__main__":
    main()
