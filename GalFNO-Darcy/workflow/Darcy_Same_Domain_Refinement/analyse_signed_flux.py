#!/usr/bin/env python3
"""Signed transverse-flow and collection-plane diagnostics from saved Darcy predictions."""
import argparse
from pathlib import Path

import numpy as np

import darcy_preparation as prep
from compare_refinement import index_metrics, metrics_for
from experiments import EPOCH, RETRACES, array, digest, read, setup_case
from run_refinement import DEFAULT_C, DEFAULT_RUN, HERE, TRAIN_DATA, matching_c, plan, verify_fine, write_csv


DEFAULT_A = HERE.parent / "Darcy_Generalization_Experiments" / "A_Independent_4_5"
PATTERN = "transverse_pattern_departure_pct"
THROUGHFLOW = "collection_throughflow_departure_pct"
RMS = "transverse_rms_discrepancy_pct"
RESIDUAL = "transverse_residual_pct"
SIGNED = (PATTERN, THROUGHFLOW)
PCT_FIELDS = (*SIGNED, RMS, RESIDUAL)
ROW_FIELDS = ("cohort", "case", "id", "gstools_seed", "retraces", *PCT_FIELDS,
              "collection_throughflow_fipy", "collection_throughflow_galfno")


def diagnostics(ref_qx, ref_qy, pred_qx, pred_qy, u, dy):
    """Reference in physical units; archived predictions in units of U."""
    nx = ref_qy.shape[1]
    if nx % 8:
        raise ValueError("The collection plane x = 7 Lx / 8 must be on a face.")
    col = 7 * nx // 8
    ref = np.asarray(ref_qy[1:-1, :], dtype=np.float64).ravel() / u
    pred = np.asarray(pred_qy[1:-1, :], dtype=np.float64).ravel()
    if not np.isfinite(ref).all() or not np.isfinite(pred).all():
        raise ValueError("Nonfinite transverse face flux.")
    norm = np.linalg.norm(ref)
    if norm <= 1e-12:
        raise ValueError("FiPy transverse RMS normalization is degenerate.")
    delta = pred - ref
    alpha = np.dot(ref, delta) / (norm * norm)
    q0 = np.sum(ref_qx[:, col], dtype=np.float64) * dy
    q1 = np.sum(pred_qx[:, col], dtype=np.float64) * u * dy
    if not np.isfinite([q0, q1]).all() or q0 <= 1e-12 * u * dy * ref_qx.shape[0]:
        raise ValueError("FiPy throughflow at the collection plane must be positive.")
    return {
        PATTERN: 100 * alpha, THROUGHFLOW: 100 * (q1 - q0) / q0,
        RMS: 100 * np.linalg.norm(delta) / norm,
        RESIDUAL: 100 * np.linalg.norm(delta - alpha * ref) / norm,
        "collection_throughflow_fipy": q0, "collection_throughflow_galfno": q1,
    }


def check_summary(path, expected):
    actual = read(path)
    if any(actual.get(key) != val for key, val in expected.items()):
        raise ValueError(f"Prediction metadata do not match the requested fields: {path}")


def check_stage_rows(rows, meta, archived):
    if set(archived) != {(id_, s) for id_, _, _ in rows for s in range(RETRACES + 1)}:
        raise ValueError("Archive does not contain the expected cohort and retrace stages.")
    for i, (id_, source, seed) in enumerate(rows):
        for s in range(RETRACES + 1):
            z = archived[id_, s]
            if (z["case"] != meta["case"] or
                    tuple(int(z[k]) for k in ("source_row", "gstools_seed", "prediction_row"))
                    != (source, seed, i)):
                raise ValueError(f"Archive row does not match realization {id_}.")


def measure(label, folder, meta, selection, pred_dir, archived, n_pred):
    ref_x, ref_y = (array(folder, key, meta["n"], meta) for key in ("Qx", "Qy"))
    pred_x, pred_y = (np.load(pred_dir / f"{key}_over_U.npy", mmap_mode="r", allow_pickle=False)
                      for key in ("Qx", "Qy"))
    for pred, ref in ((pred_x, ref_x), (pred_y, ref_y)):
        if pred.shape != (n_pred, *ref.shape[1:]) or pred.dtype != np.float32:
            raise ValueError(f"Unexpected prediction shape or dtype in {pred_dir}.")
    results = []
    for id_, source, seed in selection:
        archive_row = archived[id_, RETRACES]
        pred = int(archive_row["prediction_row"])
        try:
            values = diagnostics(ref_x[source], ref_y[source], pred_x[pred], pred_y[pred],
                                 meta["U"], meta["dy"])
        except ValueError as error:
            raise ValueError(f"{label}, realization {id_}: {error}") from error
        # Also checks that the final prediction arrays use the archived row order
        # and units, within the precision of the original float32 calculation.
        if not np.isclose(values[RMS], float(archive_row["qy_interior_pct"]),
                          rtol=5e-5, atol=5e-5):
            raise ValueError(f"{label}, ID {id_}: recalculated q_y RMS differs from the archive.")
        results.append(dict(cohort=label, case=meta["case"], id=id_, gstools_seed=seed,
                            retraces=RETRACES, **values))
    return results


def experiment_a(args):
    data, pred = args.a_data or args.experiment_a / "Data", args.a_predictions or args.experiment_a / "Predictions"
    folder, meta, rows = setup_case(data, "A")
    check_summary(pred / "Final_Summary.json", dict(
        experiment="A", smoke_test=False, n=len(rows), case=meta["case"], epoch=EPOCH,
        retraces=RETRACES, checkpoint_sha256=digest(args.run / "Model_best.pth"),
        splits_sha256=digest(data / "Splits.csv"), source_split="inference",
        **{k: meta[k] for k in ("grid_ny_nx", "dx", "dy", "U", "domain_in_lambda")}))
    archived = index_metrics(pred / "Stage_Metrics.csv")
    check_stage_rows(rows, meta, archived)
    return measure("A_4_5", folder, meta, rows, pred, archived, len(rows))


def experiment_b(args):
    out = args.experiment_b
    coarse_dir, coarse, original, ck_hash, split_hash, coarse_archive = matching_c(
        args.training_data, args.control, args.run)
    manifest = read(out / "Manifest.json")
    count = manifest["pilot_size"]
    if manifest["smoke_test"] or not 2 <= count <= 100:
        raise ValueError("Use the completed Experiment B cohort, not a smoke test.")
    fine, paired, expected = plan(coarse, original, count, False, ck_hash, split_hash)
    fine_dir, pred = out / "Data", out / "Predictions"
    verify_fine(fine_dir, fine, expected)
    check_summary(pred / "Final_Summary.json", dict(
        experiment="D", n=count, case=fine["case"], epoch=EPOCH, retraces=RETRACES,
        checkpoint_sha256=ck_hash, manifest_sha256=digest(out / "Manifest.json"),
        **{k: fine[k] for k in ("grid_ny_nx", "dx", "dy", "U", "domain_in_lambda")}))
    fine_archive = index_metrics(pred / "Stage_Metrics.csv")
    metrics_for(paired, fine_archive, coarse_archive, fine["case"])
    fine_selection = [(id_, i, seed) for i, (id_, _, seed) in enumerate(paired)]
    return (
        measure("B_2_4_original", coarse_dir, coarse, paired, args.control / "Predictions",
                coarse_archive, len(original)),
        measure("B_2_8_refined", fine_dir, fine, fine_selection, pred, fine_archive, count),
    )


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    p = np.percentile(a, [5, 25, 50, 75, 95])
    return dict(n=len(a), mean=float(a.mean()), p05=float(p[0]), q1=float(p[1]),
                median=float(p[2]), q3=float(p[3]), p95=float(p[4]),
                n_negative=int(np.count_nonzero(a < 0)), n_zero=int(np.count_nonzero(a == 0)),
                n_positive=int(np.count_nonzero(a > 0)))


def paired_changes(coarse, fine):
    def keyed(rows):
        return {(r["id"], r["gstools_seed"]): r for r in rows}
    c, f = keyed(coarse), keyed(fine)
    if c.keys() != f.keys() or len(c) != len(coarse) or len(f) != len(fine):
        raise ValueError("B diagnostics must compare the same distinct realization IDs and seeds.")
    return [dict(id=id_, gstools_seed=seed,
                 **{f"{metric}_fine_minus_original_pp": f[id_, seed][metric] - c[id_, seed][metric]
                    for metric in SIGNED})
            for id_, seed in c]


def plot(groups, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"A_4_5": "A: 4/5", "B_2_4_original": "B: 2/4\nOriginal",
              "B_2_8_refined": "B: 2/8\nRefined"}
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), layout="constrained")
    for ax, metric, title in zip(axes, SIGNED, ("Transverse pattern", "Collection-plane throughflow")):
        ax.axhline(0, color="0.35", linewidth=0.85, zorder=0)
        # Stable horizontal offsets let paired B points be followed across grids.
        offsets = {}
        for j, rows in enumerate(groups):
            keys = [(r["id"], r["gstools_seed"]) for r in rows]
            offsets[j] = dict(zip(sorted(keys), np.random.default_rng(239).uniform(-.14, .14, len(keys))))
        if groups[-1][0]["cohort"] == "B_2_8_refined":
            j = len(groups) - 2
            values_by_pair = {(r["id"], r["gstools_seed"]): r[metric] for r in groups[j + 1]}
            for r in groups[j]:
                key = r["id"], r["gstools_seed"]
                ax.plot([j + offsets[j][key], j+1 + offsets[j+1][key]],
                        [r[metric], values_by_pair[key]], color="0.6", alpha=.45, lw=.65, zorder=1)
        for j, rows in enumerate(groups):
            vs = [r[metric] for r in rows]
            x = [j + offsets[j][r["id"], r["gstools_seed"]] for r in rows]
            lo, mid, hi = np.percentile(vs, [25, 50, 75])
            ax.scatter(x, vs, s=13, color="#0072B2", alpha=.58, edgecolors="none", zorder=2)
            ax.vlines(j, lo, hi, color="0.15", lw=2, zorder=3)
            ax.hlines(mid, j-.17, j+.17, color="0.15", lw=2, zorder=4)
        ax.set_xticks(range(len(groups)), [labels[r[0]["cohort"]] for r in groups])
        ax.set_xlim(-.42, len(groups)-.58)
        ax.set_ylabel("Signed departure (%)")
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"Signed_Flux_Diagnostics.{suffix}", dpi=220)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=("A", "B"), help="Run one experiment; default is both.")
    p.add_argument("--experiment-a", type=Path, default=DEFAULT_A, help="Root of the independent 4/5 archive.")
    p.add_argument("--a-data", type=Path, help="Override Experiment A's Data directory.")
    p.add_argument("--a-predictions", type=Path, help="Override Experiment A's Predictions directory.")
    p.add_argument("--experiment-b", type=Path, default=HERE / "Pilot_20", help="Root of the completed mesh refinement.")
    p.add_argument("--training-data", type=Path, default=TRAIN_DATA)
    p.add_argument("--control", type=Path, default=DEFAULT_C)
    p.add_argument("--run", type=Path, default=DEFAULT_RUN)
    p.add_argument("--output", type=Path)
    p.add_argument("--no-plot", action="store_true", help="Write only CSV and JSON; Matplotlib is not needed.")
    args = p.parse_args()
    out = (args.output or HERE / ("Signed_Flux_Diagnostics" + (f"_{args.only}" if args.only else ""))).resolve()
    groups = []
    paired = None
    try:
        if args.only != "B":
            groups.append(experiment_a(args))
        if args.only != "A":
            coarse, fine = experiment_b(args)
            groups.extend((coarse, fine))
            paired = paired_changes(coarse, fine)
    except (OSError, ValueError, KeyError) as error:
        p.error(str(error))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "Signed_Flux_By_Realization.csv", ROW_FIELDS,
              ([r[k] for k in ROW_FIELDS] for rows in groups for r in rows))
    report = dict(epoch=EPOCH, geometry_updates=RETRACES, all_realizations_included=True,
                  collection_x_over_Lx=7/8, cohorts={
                      g[0]["cohort"]: {key: stats([r[key] for r in g]) for key in PCT_FIELDS}
                      for g in groups})
    if paired is not None:
        fields = tuple(paired[0])
        write_csv(out / "Signed_Flux_B_Paired_Changes.csv", fields,
                  ([r[k] for k in fields] for r in paired))
        report["paired_B_fine_minus_original_pp"] = {
            k: stats([r[k] for r in paired]) for k in fields[2:]}
    prep.write_json(out / "Signed_Flux_Summary.json", report)
    if not args.no_plot:
        plot(groups, out)
    print(f"Signed flux diagnostics saved to {out}")


if __name__ == "__main__":
    main()
