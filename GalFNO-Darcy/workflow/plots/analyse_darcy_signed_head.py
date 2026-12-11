#!/usr/bin/env python3
"""Calculate signed head error for Table 4 and, with the original sample, Table 5."""

import argparse
import sys
from pathlib import Path

import numpy as np

from analyse_darcy_holdout_bias import signed_departures
from darcy_plot_common import CASES, Predictor, SplitIndex, TestStats, chunks, read_rows, relative, write_rows


def head_error(ref, pred):
    """Mean head difference in one realization, as a percentage of its FiPy RMS head."""
    r, p = np.asarray(ref, dtype=float), np.asarray(pred, dtype=float)
    if r.shape != p.shape or r.ndim != 2 or not np.isfinite(r).all() or not np.isfinite(p).all():
        raise ValueError("Head comparison needs two finite, matching cell-centre fields.")
    scale = np.sqrt(np.mean(r**2))
    if scale <= 1e-12:
        raise ValueError("FiPy RMS head is too small to normalize.")
    return 100.0 * np.mean(p-r) / scale


def original_table5_ids(path, index):
    selected = {c: [] for c in CASES}
    for row in read_rows(path):
        c, i, j = row["case"], int(row["id"]), int(row["row"])
        if c not in selected or i not in index.ids[c]["test"] or j != index.rows[c, i]:
            raise ValueError(f"The Table 5 selection does not match the held-out split: {row}")
        selected[c].append(i)
    if any(len(ids) != 20 or len(set(ids)) != 20 for ids in selected.values()):
        raise ValueError("The original Table 5 selection must have 20 distinct test fields per group.")
    return selected


def evaluate_fresh(model, case, ids):
    """Reproduce the straight-path start and two updates used in Table 5."""
    _, arrays, (dx, dy, _) = model.data.cases[case]
    selected = [model.index.rows[case, i] for i in ids]
    raw = np.array(arrays["Inputs"][selected], dtype=np.float32, copy=True)
    trace_job = sys.modules["train_darcy_manuscript"].trace_job
    for step in range(3):
        with model.torch.inference_mode():
            tensor = model.torch.from_numpy(np.ascontiguousarray(raw)).to(model.device)
            values = tuple(v.cpu().numpy() for v in model.net(tensor))
        if not all(np.isfinite(v).all() for v in values):
            raise ValueError(f"Non-finite prediction in {case}, stage {step}.")
        if step < 2:
            reconstructed = [trace_job((dx, dy, y, x, v))[0]
                             for y, x, v in zip(raw[:, 0], *values[1:])]
            geometry = np.stack(reconstructed)
            if geometry.shape != raw[:, 4:7].shape or not np.isfinite(geometry).all():
                raise ValueError(f"Invalid regenerated geometry in {case}, stage {step}.")
            raw[:, 4:7] = geometry
    return values


def metrics(ref, pred, j):
    r, p = tuple(v[j] for v in ref), tuple(v[j] for v in pred)
    gy, gx = signed_departures(r[1], r[2], p[1], p[2])
    return (head_error(r[0], p[0]), gx, gy, *(relative(r[k], p[k], k) for k in range(3)))


def summary(values):
    v = np.asarray(values, dtype=float)
    return (len(v), *np.median(v[:, :3], axis=0), *np.sqrt(np.mean(v[:, 3:]**2, axis=0)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="Completed manuscript training run.")
    p.add_argument("dataset", type=Path, help="Original Manuscript_Data directory.")
    p.add_argument("--table5-selection", type=Path,
                   help="Selected_Fields.csv from the original 240-field retrace study.")
    p.add_argument("--output", type=Path, help="Default: RUN/Signed_Head_and_Discharge.")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    a = p.parse_args()
    if min(a.batch, a.threads) < 1:
        p.error("--batch and --threads must be positive.")
    index = SplitIndex.load(a.run, a.dataset)
    stats = TestStats.load(a.run, index, screened=False, targets=(1, 2))
    if (stats.summary["epoch"], stats.summary["geometry_epoch"]) != (239, 150):
        p.error("Expected the manuscript's checkpoint 239 and Geometry_150.")
    if any(len(index.ids[c]["test"]) != 100 for c in CASES):
        p.error("Expected 100 test realizations in each conductivity group.")
    selection = original_table5_ids(a.table5_selection, index) if a.table5_selection else None
    model = Predictor(a, index, stats)
    rows = []
    for case in CASES:
        for ids in chunks(index.ids[case]["test"], a.batch):
            r, v = model.batch(case, ids)
            rows.extend(("Table4_full_test", case, i, *metrics(r, v, j)) for j, i in enumerate(ids))
        if selection:
            for ids in chunks(selection[case], a.batch):
                r, archived = model.batch(case, ids)
                rows.extend(("Table5_saved_epoch150", case, i, *metrics(r, archived, j))
                            for j, i in enumerate(ids))
                fresh = evaluate_fresh(model, case, ids)
                rows.extend(("Table5_two_fresh_retraces", case, i, *metrics(r, fresh, j))
                            for j, i in enumerate(ids))
        print(f"Completed {case}", flush=True)
    expected = {"Table4_full_test": (1200, [0.408, 2.453, 5.109])}
    if selection:
        expected.update(Table5_saved_epoch150=(240, [0.388, 2.372, 5.004]),
                        Table5_two_fresh_retraces=(240, [0.736, 3.020, 9.585]))
    summaries = []
    for label, (n, published) in expected.items():
        s = summary([row[3:] for row in rows if row[0] == label])
        if s[0] != n or not np.allclose(s[4:], published, rtol=0, atol=.015):
            raise ValueError(f"{label}: RMS values {s[4:]} do not reproduce the manuscript's {published}.")
        summaries.append((label, *s))
    out = a.output or a.run/"Signed_Head_and_Discharge"
    out.mkdir(parents=True, exist_ok=True)
    fields = ("head_signed_error_pct", "qx_plane_signed_error_pct", "qy_pattern_signed_error_pct",
              "head_rms_pct", "qx_rms_pct", "qy_rms_pct")
    write_rows(out/"Signed_Errors_By_Realization.csv", ("evaluation", "case", "id", *fields), rows)
    write_rows(out/"Signed_Error_Table_Summary.csv",
               ("evaluation", "n", *("median_"+k for k in fields[:3]), *("pooled_"+k for k in fields[3:])),
               summaries)
    print(out/"Signed_Error_Table_Summary.csv")


if __name__ == "__main__":
    main()
