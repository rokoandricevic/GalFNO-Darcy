#!/usr/bin/env python3
"""Measure signed discharge departures on the manuscript's held-out test set."""

import argparse
from pathlib import Path

import numpy as np

from darcy_plot_common import CASES, RS, VARS, Predictor, SplitIndex, TestStats, chunks, write_rows

SIGNED = ("transverse_pattern_departure_pct", "collection_throughflow_departure_pct")
RMS = ("head_pct", "qx_interior_pct", "qy_interior_pct")
OUT_FIELDS = ("case", "id", "retained_by_existing_iqr", *SIGNED, *RMS)


def signed_departures(qx_ref, qy_ref, qx_pred, qy_pred):
    """Inputs use the same units for a given realization (q/U or physical units)."""
    qx_ref, qy_ref, qx_pred, qy_pred = [
        np.asarray(a, dtype=np.float64) for a in (qx_ref, qy_ref, qx_pred, qy_pred)
    ]
    if any(a.ndim != 2 or not np.isfinite(a).all() for a in (qx_ref, qy_ref, qx_pred, qy_pred)):
        raise ValueError("Expected finite 2-D face-discharge arrays.")
    ny, nx_plus_one = qx_ref.shape
    nx = nx_plus_one - 1
    if nx < 8 or nx % 8 or ny < 2 or qx_pred.shape != qx_ref.shape or (
        qy_ref.shape != (ny + 1, nx) or qy_pred.shape != qy_ref.shape
    ):
        raise ValueError("Incompatible native face grids or collection-plane location.")

    ry = qy_ref[1:-1, :].ravel()
    py = qy_pred[1:-1, :].ravel()
    energy = np.dot(ry, ry)
    col = 7 * nx // 8
    rq = np.sum(qx_ref[:, col])
    pq = np.sum(qx_pred[:, col])
    # Common normalization and face width cancel in these relative measures.
    if energy <= 1e-24 or rq <= 1e-12 * ny:
        raise ValueError("FiPy transverse pattern or eastward throughflow is too small to normalize.")
    return 100.0 * np.dot(ry, py - ry) / energy, 100.0 * (pq - rq) / rq


def collect(predictor, index, stats, batch_size):
    rows = []
    for case in CASES:
        kept = set(stats.kept[case])
        for ids in chunks(index.ids[case]["test"], batch_size):
            ref, pred = predictor.batch(case, ids)
            for j, field in enumerate(ids):
                try:
                    values = signed_departures(ref[1][j], ref[2][j], pred[1][j], pred[2][j])
                except ValueError as exc:
                    raise ValueError(f"{case}, realization {field}: {exc}") from exc
                rows.append((case, field, int(field in kept), *values, *stats.raw[case, field]))
        print(f"{case}: {len(index.ids[case]['test'])} fields; {len(kept)} retained", flush=True)
    return rows


def summarize(rows):
    summary = []
    for case in (*CASES, "pooled"):
        full = [r for r in rows if case == "pooled" or r[0] == case]
        retained = [r for r in full if r[2]]
        for label, group in (("all", full), ("existing_iqr", retained)):
            signed = np.asarray([r[3:5] for r in group])
            errors = np.asarray([r[5:] for r in group])
            quartiles = np.percentile(signed, (25, 50, 75), axis=0, method="linear").T
            summary.append((case, label, len(group), *quartiles.ravel(),
                            *np.sqrt(np.mean(errors**2, axis=0))))
    return summary


def table_source(summary):
    cells = {(row[0], row[1]): row[2:] for row in summary}

    def interval(values):
        q1, med, q3 = values
        def fmt(x):
            return "0.00" if abs(x) < .005 else f"{x:+.2f}"
        return "$" + f"{fmt(med)}\\;[{fmt(q1)},\\,{fmt(q3)}]" + "$"

    opening = r"""\begin{table}[htbp]
\centering
\small
\caption{Signed discharge departures from FiPy (\%) on the original grid at
checkpoint 239 with the archived epoch-150 geometry. The transverse metric
measures change in the strength of the FiPy transverse flow pattern; the
throughflow metric measures the change in net longitudinal discharge at
the particle collection plane. Entries are medians [25th, 75th percentiles]
across realizations. Each group is identified by log-conductivity variance
and cells per integral correlation length. The screened columns use the
existing two-sided interquartile-range selection on the unsigned discharge
errors.}
\label{tab:signed-original-grid}
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
& \multicolumn{3}{c}{All test realizations} & \multicolumn{3}{c}{After screening}\\
\cmidrule(lr){2-4}\cmidrule(l){5-7}
Group & $n$ & Transverse & Throughflow & $n$ & Transverse & Throughflow\\
\midrule"""
    lines = [opening]
    for case in (*CASES, "pooled"):
        if case == "pooled":
            lines.append(r"\midrule")
            name = "Pooled"
        else:
            i, j = divmod(CASES.index(case), len(RS))
            name = "$" + f"{VARS[i]} / {RS[j]}" + "$"
        row = [name]
        for label in ("all", "existing_iqr"):
            n, *values = cells[case, label]
            row.extend((str(n), interval(values[:3]), interval(values[3:6])))
        lines.append(" & ".join(row) + r"\\")
    lines.extend((r"\bottomrule", r"\end{tabular}", r"\end{table}"))
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="Completed manuscript training run.")
    p.add_argument("dataset", type=Path, help="Original Manuscript_Data directory.")
    p.add_argument("--output", type=Path, help="Default: RUN/Holdout_Signed_Discharge.")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = p.parse_args()
    if args.batch < 1 or args.threads < 1:
        p.error("--batch and --threads must be positive.")
    index = SplitIndex.load(args.run, args.dataset)
    stats = TestStats.load(args.run, index, screened=True, targets=(1, 2))
    if (stats.summary["epoch"], stats.summary["geometry_epoch"]) != (239, 150):
        p.error("Use the manuscript's epoch-239 checkpoint with Geometry_150.")
    if any(len(index.ids[c]["test"]) != 100 for c in CASES):
        p.error("Expected exactly 100 held-out realizations in each of the 12 groups.")
    if sum(len(stats.kept[c]) for c in CASES) != 1146:
        p.error("The existing IQR selection must retain the manuscript's 1,146 realizations.")

    rows = collect(Predictor(args, index, stats), index, stats, args.batch)
    summary = summarize(rows)
    out = args.output or args.run / "Holdout_Signed_Discharge"
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "Holdout_Signed_Discharge.csv", OUT_FIELDS, rows)
    bounds = tuple(f"{name}_{stat}" for name in SIGNED for stat in ("q25", "median", "q75"))
    write_rows(out / "Holdout_Signed_Discharge_By_Group.csv",
               ("case", "cohort", "n", *bounds, *(f"pooled_rms_{k}" for k in RMS)), summary)
    (out / "Table_Signed_Discharge.tex").write_text(table_source(summary), encoding="utf-8")
    print(f"Saved per-field results and grouped summaries to {out}")


if __name__ == "__main__":
    main()
