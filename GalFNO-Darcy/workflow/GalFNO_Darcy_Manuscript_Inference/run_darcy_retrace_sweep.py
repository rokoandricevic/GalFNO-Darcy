#!/usr/bin/env python3
"""Evaluate the frozen manuscript GalFNO on var_4_r5, after 0, 1, 2, and 3 successive retraces."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
TRAINER = BASE / "GalFNO_Darcy_Manuscript_Trainer"
DEFAULT_RUN = TRAINER / "Runs" / "Joint_20261118_191640"
SHAPES = {"Inputs": (8, 64, 128), "Head": (64, 128),
          "Qx": (64, 129), "Qy": (65, 128)}
METRICS = ("head_pct", "qx_interior_pct", "qy_interior_pct")
METHODS = tuple(f"retrace_{i}" for i in range(4))


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def array(folder, key, n):
    path = folder / f"{key}.npy"
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    if a.shape != (n, *SHAPES[key]) or a.dtype != np.float32:
        raise ValueError(f"Unexpected shape or dtype: {path}")
    return a


def setup_case(root, case, expected, split, names):
    folder = root / case
    m = json_read(folder / "Dataset_Metadata.json")
    n = int(m["n"])
    if (m["case"] != case or m["channel_order"] != names or m["grid_ny_nx"] != [64,128]):
        raise ValueError(f"Unexpected channel or grid metadata: {folder}")
    if not all(json_read(folder / f"{stage}_progress.json")["completed_rows"] == n
               for stage in ("solve", "assemble")):
        raise ValueError(f"Finish the solve and assemble stages first: {folder}")
    dx, dy, u = (float(m[k]) for k in ("dx", "dy", "U"))
    var, r = (4, 5) if case == "var_4_r5" else (3, 4)
    if (min(dx,dy,u) <= 0 or not np.allclose([dx,dy], [2/r,2/r])
            or not np.isclose(m["lambda_integral_scale"], 2)
            or m["variance"] != var or m["cells_per_lambda"] != r
            or not np.allclose(m["domain"], [128*dx,64*dy])
            or not np.isclose(u, 1/(128*dx))):
        raise ValueError(f"Unexpected variance, spacing, or flux scale: {folder}")
    with (root/"Splits.csv").open(newline="") as f:
        rows = sorted((int(r["id"]), int(r["row"]), int(r["gstools_seed"]))
                      for r in csv.DictReader(f) if r["case"]==case and r["split"]==split)
    if (len(rows) != expected or len({row for _,row,_ in rows}) != expected
            or len({seed for _,_,seed in rows}) != expected
            or any(not (0 <= row < n and id_ == row+1) for id_,row,_ in rows)
            or {id_ for id_,_,_ in rows} != set(m["split_ids"][split])
            or (split == "inference" and n != expected)):
        raise ValueError(f"Unexpected {split} IDs or seeds for {case}.")
    for key in ("Head", "Qx", "Qy"):
        if not (folder / f"{key}.npy").is_file():
            raise FileNotFoundError(folder / f"{key}.npy")
    return folder, m, rows


def open_predictions(out, n):
    files = ("Head", "Qx_over_U", "Qy_over_U")
    return tuple(np.lib.format.open_memmap(out/f"{filename}.npy", mode="w+",
                                          dtype=np.float32, shape=(n,*SHAPES[key]))
                 for filename, key in zip(files, ("Head","Qx","Qy")))


def predict(trainer, net, torch, device, folder, meta, rows, out, batch, workers):
    """Construct predictions using only raw channels and GalFNO fluxes."""
    n = len(rows)
    inputs = array(folder, "Inputs", meta["n"])
    geometry_scale = net.sd[:, 4:7].cpu().numpy().astype(np.float64)
    pred = {mode: open_predictions(out/mode, n) for mode in METHODS}
    fractions = np.full((len(METHODS), n), np.nan)
    channel_change = np.full((len(METHODS), n), np.nan)
    pool = (ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
            if workers > 1 else nullcontext())
    with pool as pool, torch.inference_mode():
        for start in range(0, n, batch):
            stop = min(start + batch, n)
            inds = [r[1] for r in rows[start:stop]]
            x = inputs[inds]  # advanced indexing copies data; source is read-only
            if not np.isfinite(x).all():
                raise ValueError(f"Non-finite inputs in output rows {start}–{stop-1}.")

            for k, mode in enumerate(METHODS):
                result = tuple(t.cpu().numpy() for t in net(torch.from_numpy(x).to(device)))
                if not all(np.isfinite(p).all() for p in result):
                    raise RuntimeError(f"Non-finite prediction in {mode}, rows {start}–{stop-1}.")
                for dest, values in zip(pred[mode], result):
                    dest[start:stop] = values
                if k == len(METHODS) - 1:
                    break

                # Use the immediately preceding prediction to make the next inputs.
                # Same tracer contract as training: dx, dy, raw ln K, native q/U.
                jobs = [(meta["dx"], meta["dy"], y, qx, qy)
                        for y, qx, qy in zip(x[:, 0], result[1], result[2])]
                traces = list(pool.map(trainer.trace_job, jobs) if pool else map(trainer.trace_job, jobs))
                geom = np.stack([g for g, _ in traces])
                fraction = np.array([f for _, f in traces])
                if (geom.shape != (len(inds), 3, 64, 128) or not np.isfinite(geom).all()
                        or not np.isfinite(fraction).all() or np.any((fraction < 0) | (fraction > 1))):
                    raise RuntimeError("The tracer returned invalid channels or completion fractions.")
                fractions[k+1, start:stop] = fraction
                # Calculate change in checkpoint-standardized units to account for
                # the different units and scales of the three updated channels.
                delta = (geom.astype(np.float64) - x[:, 4:7]) / geometry_scale
                channel_change[k+1, start:stop] = np.sqrt(np.mean(delta**2, axis=(1, 2, 3)))
                x[:, 4:7] = geom

            print(f"Completed all four passes for {stop}/{n} fields", flush=True)
    for arrays in pred.values():
        for a in arrays:
            a.flush()
    return pred, fractions, channel_change


def score(trainer, torch, folder, meta, rows, pred, fractions, channel_change, out, batch):
    # FiPy/reference values are opened only after all predictions are saved.
    refs = [array(folder, k, meta["n"]) for k in ("Head","Qx","Qy")]
    dx, dy, u = (meta[k] for k in ("dx","dy","U"))
    n = len(rows)
    errors = {}
    net_rms = {}
    with torch.inference_mode():
        for mode, p in pred.items():
            e, b = [], []
            for i in range(0,n,batch):
                ids = [row for _,row,_ in rows[i:i+batch]]
                a = tuple(torch.from_numpy(np.array(x[i:i+len(ids)])) for x in p)
                r = (torch.from_numpy(refs[0][ids]), torch.from_numpy(refs[1][ids]/u),
                     torch.from_numpy(refs[2][ids]/u))
                e.extend(trainer.relative(a,r).numpy())
                imbalance = dy*torch.diff(a[1],dim=-1)+dx*torch.diff(a[2],dim=-2)
                b.extend(imbalance.square().mean((1,2)).sqrt().numpy())
            errors[mode] = np.array(e,dtype=float)
            net_rms[mode] = np.array(b,dtype=float)
    if not all(np.isfinite(a).all() for a in (*errors.values(),*net_rms.values())):
        raise ValueError("Non-finite scores; check the FiPy reference arrays.")
    with (out/"Retrace_Metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("case", "id", "source_row", "prediction_row", "gstools_seed", "retraces",
                    *METRICS, "cell_net_outflow_rms_q_over_u", "retrace_complete_fraction",
                    "standardized_channel_change_rms"))
        for i, (id_, row, seed) in enumerate(rows):
            for k, mode in enumerate(METHODS):
                w.writerow((meta["case"], id_, row, i, seed, k, *errors[mode][i], net_rms[mode][i],
                            fractions[k, i] if k else "", channel_change[k, i] if k else ""))
    scores = []
    for k, mode in enumerate(METHODS):
        e = errors[mode]
        item = dict(retraces=k, rms_pct=np.sqrt(np.mean(e**2, axis=0)).tolist(),
                    median_pct=np.median(e, axis=0).tolist(),
                    p95_pct=np.percentile(e, 95, axis=0).tolist(),
                    rms_cell_net_outflow_q_over_u=float(np.sqrt(np.mean(net_rms[mode]**2))))
        if k:
            prev = errors[METHODS[k-1]]
            item.update(rms_change_pp_from_previous=(np.asarray(item["rms_pct"]) -
                            scores[-1]["rms_pct"]).tolist(),
                        count_improved_vs_previous=(e < prev).sum(axis=0).tolist(),
                        count_worsened_vs_previous=(e > prev).sum(axis=0).tolist(),
                        mean_retrace_complete_fraction=float(fractions[k].mean()),
                        minimum_retrace_complete_fraction=float(fractions[k].min()),
                        median_standardized_channel_change=float(np.median(channel_change[k])))
        scores.append(item)
    return scores


def plot_curves(scores, case, n, epoch, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = [s["retraces"] for s in scores]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.4), layout="constrained", sharex=True)
    for j, (ax, label) in enumerate(zip(axes, ("Head", r"Interior $q_x$", r"Interior $q_y$"))):
        for key, title, fmt in (("rms_pct", "RMS", "o-"), ("median_pct", "Median", "s--"),
                                ("p95_pct", "95th percentile", "^:")):
            ax.plot(k, [s[key][j] for s in scores], fmt, label=title)
        ax.set(title=label, xticks=k, ylim=(0, None), xlabel="Number of retraces")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Relative error (%)")
    axes[-1].legend(fontsize=8)
    fig.suptitle(f"Exploratory retrace sweep · {case} · {n} realizations · checkpoint {epoch}")
    fig.savefig(out/"Retrace_Error_Curves.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_RUN, help="Folder of the completed joint run")
    p.add_argument("--dataset", type=Path, help="Override the prepared dataset root")
    p.add_argument("--output", type=Path, help="New folder for predictions and metrics")
    p.add_argument("--device", choices=("auto","cpu","mps","cuda"), default="auto")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--smoke-test", action="store_true", help="Use the separately prepared 8-field set")
    mode.add_argument("--control", action="store_true",
                      help="Apply the same inference procedure to the 100 original var_3_r4 test fields")
    a = p.parse_args()
    if min(a.batch,a.workers)<1:
        p.error("--batch and --workers must be positive.")

    case, split = ("var_3_r4","test") if a.control else ("var_4_r5","inference")
    dataset = (a.dataset or (BASE/"Manuscript_Data" if a.control else
               HERE/("Smoke_Inference_Data" if a.smoke_test else "Inference_Data"))).expanduser().resolve()
    run = a.run.expanduser().resolve()
    source = run if (run/"train_darcy_manuscript.py").is_file() else TRAINER
    for name in ("train_darcy_manuscript.py","hrvoje_wavelet.py","tube_faces.py"):
        if not (source/name).is_file():
            raise FileNotFoundError(f"Missing {source/name}. Keep the trainer and its two modules together.")
    sys.path.insert(0,str(source))
    import torch
    import train_darcy_manuscript as trainer

    if not callable(getattr(trainer.tube_faces,"worker_on_grid",None)):
        raise ValueError("This is not the joint-run version of tube_faces.py (missing worker_on_grid).")
    folder, meta, rows = setup_case(dataset,case,8 if a.smoke_test else 100,split,trainer.NAMES)
    if a.control and digest(dataset/"Splits.csv") != json_read(run/"Run_Config.json")["split_sha256"]:
        raise ValueError("The control dataset uses a different split from the saved training run.")

    torch.set_num_threads(4)
    device = torch.device(a.device if a.device != "auto" else
                          "mps" if torch.backends.mps.is_available() else
                          "cuda" if torch.cuda.is_available() else "cpu")
    path = run/"Model_best.pth"
    ck = torch.load(path,map_location="cpu",weights_only=True)
    summary = json_read(run/"Summary.json")
    for key in ("epoch","geometry_epoch","stage"):
        if ck[key] != summary[key]:
            raise ValueError(f"Checkpoint and completed run summary disagree on {key}.")
    if ck["stage"] != "physics":
        raise ValueError("Expected a completed physics-phase checkpoint.")
    net = trainer.GalFNO()
    net.load_state_dict(ck["state"],strict=True)
    if not torch.isfinite(net.mu).all() or not (torch.isfinite(net.sd)&(net.sd>0)).all():
        raise ValueError("Invalid saved training normalization.")
    net = net.to(device).eval().requires_grad_(False)

    target = ("Retrace_Sweep_Control_var_3_r4" if a.control else
              "Retrace_Sweep_Smoke" if a.smoke_test else "Retrace_Sweep_var_4_r5")
    out = (a.output or HERE/target).expanduser().resolve()
    print(f"{case}: {len(rows)} fields on {device}; checkpoint {ck['epoch']}", flush=True)
    out.mkdir(parents=True, exist_ok=False)
    for method in METHODS:
        (out/method).mkdir()
    pred, fractions, change = predict(trainer, net, torch, device, folder, meta, rows, out,
                                      a.batch, a.workers)
    scores = score(trainer, torch, folder, meta, rows, pred, fractions, change, out, a.batch)
    report = dict(case=case, n=len(rows), source_split=split, checkpoint=str(path),
                  checkpoint_sha256=digest(path), epoch=ck["epoch"], geometry_epoch=ck["geometry_epoch"],
                  dx=meta["dx"], dy=meta["dy"], U=meta["U"], domain_in_lambda=meta["domain_in_lambda"],
                  metric_order=list(METRICS), evaluation="exploratory",
                  prediction_rows="See prediction_row (zero-based) in Retrace_Metrics.csv",
                  method="Start with straight rows. For each next pass, retrace the previous prediction's q/U, replace inputs[:,4:7], and predict again.",
                  normalization="Saved mu and sd from the same frozen checkpoint for every pass",
                  scores=scores)
    if a.control:
        report["original_test_rms_with_stored_training_retraces_pct"] = summary["test_group_rms"][case]
    trainer.write_json(out/"Retrace_Summary.json", report)
    plot_curves(scores, case, len(rows), ck["epoch"], out)
    print("Retraces | Head RMS | Interior qx RMS | Interior qy RMS")
    for row in scores:
        print(f"{row['retraces']:>8} | " + " | ".join(f"{v:>7.3f}%" for v in row["rms_pct"]))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
