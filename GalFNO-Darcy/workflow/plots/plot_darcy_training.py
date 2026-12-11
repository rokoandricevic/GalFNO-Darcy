#!/usr/bin/env python3
"""Standalone plotting for the 12-group Darcy manuscript training results.

Edit FIGURE_STYLE below first for cosmetic changes. Run with --help
for options. No companion plotting modules are needed. The original
run and data are still required for field evaluation and tracking.
"""


import argparse
import csv
import hashlib
import importlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
VARS = ("0.25", "1", "2", "3")
RS = (2, 4, 8)
CASES = tuple(f"var_{v.replace('.', 'p')}_r{r}" for v in VARS for r in RS)
SPLITS = ("train", "validation", "test")
KEYS = ("head_pct", "qx_interior_pct", "qy_interior_pct")
SHORT = ("head", "qx", "qy")
LABELS = ("Head", r"Interior $q_x$", r"Interior $q_y$")
TIME_LABEL = r"Normalized time $t/t_{\mathrm{ref}}$"

from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm


# Figure settings: edit these first for manuscript formatting.
FIGURE_STYLE = {
    "heatmap_title": "Test RMS relative errors by group",
    "distribution_title": "Test error distributions",
    "regression_suffix": "GalFNO versus FiPy",
    "heatmap_cmap": "viridis",
    "field_head_cmap": "viridis",
    "field_flux_cmap": "RdBu_r",
    "streamline_cmap": "viridis",
    "x_label": "x",
    "y_label": "y",
    "dpi": 240,
}


# Shared data, split, and plotting utilities.
def case_label(case):
    i, j = divmod(CASES.index(case), len(RS))
    return f"{VARS[i]} / {RS[j]}"


def save(fig, out, stem):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=FIGURE_STYLE["dpi"], bbox_inches="tight")
    plt.close(fig)


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_rows(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rms(a):
    return np.sqrt(np.mean(np.asarray(a, dtype=np.float64)**2, axis=0))


def id_list(text):
    try:
        values = tuple(int(x.strip()) for x in text.split(","))
    except ValueError as e:
        raise argparse.ArgumentTypeError("Use comma-separated positive integers, e.g. 12,64.") from e
    if any(v < 1 for v in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("Entries must be distinct positive integers.")
    return values


def base_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("run", type=Path, help="Completed 12-group training run directory.")
    p.add_argument("dataset", type=Path, help="Original Manuscript_Data directory.")
    p.add_argument("--output", type=Path)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads.")
    p.add_argument("--iqr-targets", choices=("flux", "all"), default="flux",
                   help="Fence qx and qy (default) or head, qx and qy.")
    p.add_argument("--no-iqr", action="store_true", help="Unscreened sensitivity run; use a separate output folder.")
    return p


@dataclass
class SplitIndex:
    ids: dict
    rows: dict
    source: Path

    @classmethod
    def load(cls, run, dataset):
        source = dataset / "Splits.csv"
        sig = digest(source)
        archived = run / "Dataset_Splits.csv"
        if archived.is_file() and digest(archived) != sig:
            raise ValueError("Dataset Splits.csv differs from the run's Dataset_Splits.csv.")
        config = run / "Run_Config.json"
        if config.is_file():
            expect = json.loads(config.read_text()).get("split_sha256")
            if expect is not None and expect != sig:
                raise ValueError("Dataset Splits.csv does not match the training run signature.")
        ids = {c: {s: [] for s in SPLITS} for c in CASES}
        rows = {}
        for r in read_rows(source):
            c, s, i, j = r["case"], r["split"], int(r["id"]), int(r["row"])
            if c not in ids or s not in SPLITS or i != j + 1 or j < 0 or (c, i) in rows:
                raise ValueError(f"Invalid or duplicate row in Splits.csv: {r}")
            ids[c][s].append(i)
            rows[c, i] = j
        if any(not ids[c][s] for c in CASES for s in SPLITS):
            raise ValueError("Splits.csv must contain all 12 groups and three nonempty splits in each.")
        return cls(ids, rows, source)

    def resolve(self, case, split, value, mode):
        ids = self.ids[case][split]
        if mode == "position" and 1 <= value <= len(ids):
            return ids[value - 1]
        if mode == "id" and value in ids:
            return value
        raise ValueError(f"{case}: {mode} {value} is not in {split}. "
                         f"Positions run 1–{len(ids)}; use --list-ids on the training script for actual IDs.")

    def export(self, out):
        write_rows(out / "Split_IDs.csv", ("case", "split", "position", "id", "array_row"),
                   ((c, s, p, i, self.rows[c,i]) for c in CASES for s in SPLITS
                    for p, i in enumerate(self.ids[c][s], 1)))


@dataclass
class TestStats:
    __test__ = False
    summary: dict
    raw: dict
    kept: dict
    flags: dict
    bounds: list
    screened: bool
    targets: tuple

    @classmethod
    def load(cls, run, index, *, screened, targets):
        summary = json.loads((run / "Summary.json").read_text())
        raw = {}
        for r in read_rows(run / "Test_Metrics.csv"):
            key = r["case"], int(r["id"])
            vec = np.asarray([float(r[k]) for k in KEYS])
            if key in raw or not np.all(np.isfinite(vec)) or np.any(vec < 0):
                raise ValueError(f"Invalid or duplicate saved metric for {key}.")
            raw[key] = vec
        expected = {(c, i) for c in CASES for i in index.ids[c]["test"]}
        if raw.keys() != expected:
            raise ValueError("Test_Metrics.csv does not match the held-out IDs in Splits.csv.")
        kept, flags, bounds = {}, {}, []
        for c in CASES:
            ids = index.ids[c]["test"]
            errors = np.stack([raw[c, i] for i in ids])
            if not np.allclose(rms(errors), summary["test_group_rms"][c], rtol=1e-5, atol=1e-7):
                raise ValueError(f"Test_Metrics.csv and Summary.json disagree for {c}.")
            q1, q3 = np.percentile(errors, [25, 75], axis=0, method="linear")
            low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            sides = np.where(errors < low, -1, np.where(errors > high, 1, 0))
            for k in range(3):
                bounds.append((c, SHORT[k], k in targets, len(ids), q1[k], q3[k], low[k], high[k],
                               int(np.sum(sides[:, k] < 0)), int(np.sum(sides[:, k] > 0))))
            for i, side in zip(ids, sides):
                flags[c, i] = tuple(int(side[k]) if k in targets else 0 for k in range(3))
            kept[c] = [i for i in ids if not screened or not any(flags[c, i])]
            if len(kept[c]) < 2:
                raise ValueError(f"{c}: fewer than two retained test realizations.")
        return cls(summary, raw, kept, flags, bounds, screened, targets)

    def export(self, out, index):
        write_rows(out / "IQR_Fences.csv",
                   ("case", "target", "used_for_fence", "n_total", "q1_pct", "q3_pct",
                    "lower_fence_pct", "upper_fence_pct", "n_below", "n_above"), self.bounds)
        kept = {(c, i) for c in CASES for i in self.kept[c]}
        direction = {-1: "low", 0: "", 1: "high"}
        write_rows(out / "IQR_Selection.csv",
                   ("case", "id", *KEYS, *[f"{v}_flag" for v in SHORT], "retained"),
                   ((c, i, *self.raw[c,i], *(direction[f] for f in self.flags[c,i]), (c,i) in kept)
                    for c in CASES for i in index.ids[c]["test"]))
        rows = []
        for c in CASES:
            a = np.stack([self.raw[c, i] for i in index.ids[c]["test"]])
            b = np.stack([self.raw[c, i] for i in self.kept[c]])
            rows.append((c, len(a), len(b), *rms(a), *rms(b)))
        write_rows(out / "Test_Group_RMS.csv",
                   ("case", "n_total", "n_retained", *[f"full_{k}" for k in KEYS],
                    *[f"retained_{k}" for k in KEYS]), rows)

    def description(self):
        n, total = sum(map(len, self.kept.values())), len(self.raw)
        if not self.screened:
            return f"Held-out test · all {total:,} fields"
        names = ", ".join(SHORT[k] for k in self.targets)
        return f"Held-out test · {n:,}/{total:,} fields retained by 1.5×IQR ({names}, by group)"


def load_stats(a, index):
    return TestStats.load(a.run, index, screened=not a.no_iqr,
                          targets=(1, 2) if a.iqr_targets == "flux" else (0, 1, 2))


class Predictor:
    def __init__(self, a, index, stats):
        import torch
        self.torch = torch
        torch.set_num_threads(a.threads)
        source = a.run.resolve()
        if not (source / "train_darcy_manuscript.py").is_file():
            fallback = a.run.resolve().parent.parent
            if not (fallback / "train_darcy_manuscript.py").is_file():
                raise FileNotFoundError("Could not find the archived train_darcy_manuscript.py or its trainer-folder copy.")
            source = fallback
        sys.path.insert(0, str(source))
        trainer = importlib.import_module("train_darcy_manuscript")
        self.data = trainer.Fields(a.dataset)
        for c, (ids, _, _) in self.data.cases.items():
            for s in SPLITS:
                if [int(i) for i in ids[s]] != [index.rows[c, i] for i in index.ids[c][s]]:
                    raise ValueError(f"Archived trainer and saved split differ for {c}, {s}.")
        ck = torch.load(a.run / "Model_best.pth", map_location="cpu", weights_only=True)
        if any(ck[k] != stats.summary[k] for k in ("epoch", "geometry_epoch")):
            raise ValueError("Model_best.pth and Summary.json disagree on the checkpoint or geometry epoch.")
        self.data.set_geometry(a.run, ck["geometry_epoch"])
        self.device = torch.device(a.device)
        self.net = trainer.GalFNO().to(self.device)
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.index, self.stats = index, stats

    def batch(self, case, ids):
        with self.torch.inference_mode():
            rows = np.asarray([self.index.rows[case, i] for i in ids])
            inputs, target, _ = self.data.get(case, rows, self.device)
            pred = self.net(inputs)
            ref, pre = ([v.cpu().numpy() for v in fields] for fields in (target, pred))
        for j, i in enumerate(ids):
            if not all(np.isfinite(v[j]).all() for v in (*ref, *pre)):
                raise ValueError(f"Nonfinite model or reference field for {case} ID {i}.")
            if (case, i) in self.stats.raw:
                actual = np.asarray([relative(ref[k][j], pre[k][j], k) for k in range(3)])
                if not np.allclose(actual, self.stats.raw[case,i], rtol=.025, atol=.08):
                    raise ValueError(f"Prediction does not reproduce saved test metrics: {case} ID {i}.")
        return ref, pre


def interior(a, k):
    return (a, a[..., 1:-1], a[..., 1:-1, :])[k]


def relative(ref, pred, k):
    x = np.asarray(interior(ref, k), dtype=np.float64)
    y = np.asarray(interior(pred, k), dtype=np.float64)
    return 100 * np.sqrt(np.sum((y-x)**2) / max(np.sum(x**2), 1e-24))


def chunks(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i+size]


# Native staggered-face trajectory tracker.
STATES = ("arrived", "time_limit", "domain_exit", "stagnation", "crossing_limit")


def face_time(z,lo,hi):
    """Time to the next reachable face; z is a fractional cell coordinate."""
    v=(1-z)*lo+z*hi
    g=hi-lo
    step=np.zeros(z.shape,dtype=np.int8)
    step[(v>0)&(hi>0)]=1
    step[(v<0)&(lo<0)]=-1
    t=np.full(z.shape,np.inf)
    m=step!=0
    if np.any(m):
        v0=v[m]
        delta=(step[m]>0).astype(float)-z[m]
        end=np.where(step[m]>0,hi[m],lo[m])
        gg=g[m]
        w=gg*delta/v0
        near=np.abs(w)<1e-6
        edge_t=np.empty_like(w)
        edge_t[near]=(delta[near]/v0[near])*(1-w[near]/2+w[near]**2/3)
        stable=(~near)&(w>-.5)&(w<1)
        edge_t[stable]=np.log1p(w[stable])/gg[stable]
        other=~(near|stable)
        edge_t[other]=(np.log(np.abs(end[other]))-np.log(np.abs(v0[other])))/gg[other]
        t[m]=np.maximum(0., edge_t)
    return t,step,v,g


def advance(z,v,g,t):
    # For the non-crossing coordinate only. Use the finite-cell analytic
    # solution of dz/dt = v + g*(z-z_initial), with a small-argument limit.
    u=g*t
    result=z.copy()
    active=v!=0
    small=active&(np.abs(u)<1e-6)
    result[small]+=v[small]*t[small]*(1+u[small]/2+u[small]**2/6)
    middle=active&(~small)&(u<600)
    result[middle]+=v[middle]/g[middle]*np.expm1(u[middle])
    big=active&(u>=600)
    result[big]+=np.sign(v[big])*np.exp(np.log(np.abs(v[big]))-np.log(g[big])+u[big])
    return np.clip(result,0.,1.)


def track(qx,qy,dx,dy,x_release,x_collect,seed_y,horizon,max_crossings,save_paths=False):
    """Return elapsed time t/t_ref and status for each particle.

    qx and qy are Darcy discharges scaled by U, on native staggered faces.
    Each cell uses linear interpolation of each normal component between
    its two opposite faces. The next crossing time is solved analytically.
    x_release and x_collect are face column indices; seed_y is in cell units.
    """
    qx=np.asarray(qx,dtype=float); qy=np.asarray(qy,dtype=float)
    ny,nx=qx.shape[0],qx.shape[1]-1
    if (qy.shape!=(ny+1,nx) or not (0<x_release<x_collect<nx)
            or not np.all(np.isfinite(qx)) or not np.all(np.isfinite(qy))):
        raise ValueError("Invalid native face arrays or release/collection columns.")
    # X and Y are in cell widths. t_ref=n_e*(x_collect-x_release)*dx/U.
    length=(x_collect-x_release)*dx
    vx=qx*(length/dx); vy=qy*(length/dy)
    n=len(seed_y)
    ix=np.full(n,x_release,dtype=int)
    iy=np.floor(seed_y).astype(int)
    zx=np.zeros(n); zy=seed_y-iy
    time=np.zeros(n); status=np.full(n,-1,dtype=np.int8)
    paths = [[(float(x_release), float(y))] for y in seed_y] if save_paths else None
    for _ in range(max_crossings):
        p=np.flatnonzero(status<0)
        if not p.size:
            break
        j=ix[p]; i=iy[p]
        tx,sx,ux,gx=face_time(zx[p],vx[i,j],vx[i,j+1])
        ty,sy,uy,gy=face_time(zy[p],vy[i,j],vy[i+1,j])
        dt=np.minimum(tx,ty)
        stuck=~np.isfinite(dt)
        late=(~stuck)&(dt>horizon-time[p])
        status[p[stuck]]=3
        status[p[late]]=1
        if save_paths and np.any(late):
            remaining = horizon-time[p[late]]
        time[p[late]]=horizon
        go=~(stuck|late)
        if save_paths and np.any(late):
            q = p[late]
            fx = advance(zx[q], ux[late], gx[late], remaining)
            fy = advance(zy[q], uy[late], gy[late], remaining)
            for particle, xx, yy in zip(q, ix[q]+fx, iy[q]+fy):
                paths[particle].append((xx, yy))
        p=p[go]; dt=dt[go]
        if not p.size:
            continue
        hx=np.isclose(tx[go],dt,rtol=5e-13,atol=0.)
        hy=np.isclose(ty[go],dt,rtol=5e-13,atol=0.)
        step_x=np.where(hx,sx[go],0)
        step_y=np.where(hy,sy[go],0)
        time[p]+=dt
        ix[p]+=step_x; iy[p]+=step_y
        zx[p[hx]]=(step_x[hx]<0).astype(float)
        zy[p[hy]]=(step_y[hy]<0).astype(float)
        zx[p[~hx]]=advance(zx[p[~hx]],ux[go][~hx],gx[go][~hx],dt[~hx])
        zy[p[~hy]]=advance(zy[p[~hy]],uy[go][~hy],gy[go][~hy],dt[~hy])
        if save_paths:
            for particle, xx, yy in zip(p, ix[p]+zx[p], iy[p]+zy[p]):
                paths[particle].append((xx, yy))
        arrived=(step_x>0)&(ix[p]==x_collect)
        exited=(ix[p]<0)|(ix[p]>=nx)|(iy[p]<0)|(iy[p]>=ny)
        status[p[exited]]=2
        status[p[arrived]]=0
    status[status<0]=4
    return (time,status,paths) if save_paths else (time,status)


def quantile_injected(arrivals,n,p):
    """First time the ECDF reaches p of injected particles, or missing."""
    index=int(np.ceil(p*n))-1
    return float(arrivals[index]) if index<len(arrivals) else None


def arrivals_of(result):
    t,s=result
    return np.sort(t[s==0])


def comparison(results,n):
    a,b=map(arrivals_of,results)
    knots=np.unique(np.r_[0.,a,b])
    f=np.searchsorted(a,knots,side="right")/n
    g=np.searchsorted(b,knots,side="right")/n
    return 100*float(np.max(np.abs(f-g)))


# Field maps, streamline comparison, and regression panels.
STREAM_SEEDS = 21
STREAM_HORIZON = 1e4
STREAM_MAX_CROSSINGS = 4096


def relative_error_maps(reference, pred):
    """Signed error as a percent of the FiPy RMS for each variable.

    Flux RMS uses only the interior faces, as in the validation metric.
    """
    result = []
    for k, (ref, pre) in enumerate(zip(reference, pred)):
        ref = np.asarray(ref, dtype=float)
        pre = np.asarray(pre, dtype=float)
        scale = float(rms(interior(ref, k).ravel()))
        if scale <= 0 or not np.isfinite(scale):
            raise ValueError(f"Cannot normalise the {SHORT[k]} error: zero or nonfinite FiPy RMS.")
        result.append(100 * (pre - ref) / scale)
    return result


def shared_error_limit(errors):
    peak = max(float(np.max(np.abs(e))) for e in errors)
    if not np.isfinite(peak):
        raise ValueError("Error maps must be finite.")
    if peak == 0:
        return 1.
    step = 10. ** np.floor(np.log10(peak))
    return float(np.ceil(peak / step) * step)


def array_extent(shape, dx, dy, k):
    ny,nx=shape
    if k == 1:
        return (-.5*dx,(nx-.5)*dx,0,ny*dy)
    if k == 2:
        return (0,nx*dx,-.5*dy,(ny-.5)*dy)
    return (0,nx*dx,0,ny*dy)


def field_plots(case, split, slot, row, reference, pred, dx, dy, out, *,
                stream_only=False, seed_col=2, wall_margin=3.):
    folder=f"{split}_{slot:02d}"
    stem=f"{case}_id{row+1:05d}"
    maps=out/"Field_maps"/folder
    streams=out/"Field_streamlines"/folder
    streams.mkdir(parents=True,exist_ok=True)
    title=f"{split.capitalize()} example {slot} · {case} · realization {row+1}"
    if not stream_only:
        maps.mkdir(parents=True,exist_ok=True)
        field_map(reference,pred,dx,dy,title,maps,f"05_fields_{stem}")
    streamline_plot(reference,pred,dx,dy,title,streams,f"06_streamlines_{stem}",
                    seed_col=seed_col,wall_margin=wall_margin)


def draw_field_map(reference, pred, dx, dy, *, errors=None, metrics=None, limits=None):
    """Draw three rows and a single shared percent-error colorbar."""
    errors = relative_error_maps(reference, pred) if errors is None else errors
    metrics = ([relative(ref, pre, k) for k, (ref, pre) in enumerate(zip(reference, pred))]
               if metrics is None else metrics)
    top = shared_error_limit(errors)
    fig = plt.figure(figsize=(12, 6.6), layout="constrained")
    gs = fig.add_gridspec(3, 5, width_ratios=(1, 1, .040, 1, .048),
                          hspace=.08, wspace=.12)
    ny, nx = reference[0].shape
    for k, (ref, pre, err) in enumerate(zip(reference, pred, errors)):
        ext = array_extent(ref.shape, dx, dy, k)
        row = [fig.add_subplot(gs[k, j]) for j in (0, 1, 3)]
        lim = float(max(np.max(abs(ref)), np.max(abs(pre)), 1e-12))
        if limits is not None:
            vmin, vmax = limits[k]
        elif k == 0:
            vmin, vmax = min(0., float(ref.min()), float(pre.min())), max(1., lim)
        else:
            vmin, vmax = -lim, lim
        cmap = FIGURE_STYLE["field_head_cmap"] if k == 0 else FIGURE_STYLE["field_flux_cmap"]
        for ax, arr in zip(row[:2], (ref, pre)):
            m = ax.imshow(arr, origin="lower", extent=ext, interpolation="nearest",
                          vmin=vmin, vmax=vmax, cmap=cmap)
        cb = fig.colorbar(m, cax=fig.add_subplot(gs[k, 2]))
        cb.locator = plt.MaxNLocator(4)
        cb.update_ticks()
        cb.ax.tick_params(labelsize=8)
        im = row[2].imshow(err, origin="lower", extent=ext, interpolation="nearest",
                           cmap=FIGURE_STYLE["field_flux_cmap"], vmin=-top, vmax=top)
        for j, ax in enumerate(row):
            ax.set(xlim=(0, nx*dx), ylim=(0, ny*dy))
            ax.xaxis.set_major_locator(plt.MaxNLocator(5))
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
            ax.tick_params(labelsize=8, labelbottom=k==2, labelleft=j==0)
            if k == 2:
                ax.set_xlabel(FIGURE_STYLE["x_label"])
        row[0].set_ylabel(("Head", r"$q_x$", r"$q_y$")[k], fontsize=11)
        if k == 0:
            row[0].set_title("FiPy")
            row[1].set_title("GalFNO")
        row[2].set_title(("Signed relative error · RMS " if k == 0 else "RMS relative error: ")
                         + f"{metrics[k]:.2f}%", fontsize=9)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[:, 4]), ticks=np.linspace(-top, top, 5))
    cb.set_label("Relative error (%)")
    cb.ax.tick_params(labelsize=8)
    return fig


def field_map(reference,pred,dx,dy,title,out,stem):
    fig = draw_field_map(reference,pred,dx,dy)
    if title:
        fig.suptitle(title)
    save(fig,out,stem)


def stream_paths(qx,qy,dx,dy,seed_col,seed_y,q_scale):
    """End each forward trace at its first crossing of the actual east face."""
    ny,nx=qx.shape[0],qx.shape[1]-1
    # The transport tracker requires an interior collection face. A dummy
    # column makes the physical outlet interior to its bookkeeping grid.
    # An eastward crossing ends the trace before the dummy values are used.
    x=np.pad(np.asarray(qx,dtype=float)/q_scale,((0,0),(0,1)),mode="edge")
    y=np.pad(np.asarray(qy,dtype=float)/q_scale,((0,0),(0,1)),mode="edge")
    _,status,paths=track(x,y,dx,dy,seed_col,nx,seed_y,STREAM_HORIZON,
                         STREAM_MAX_CROSSINGS,save_paths=True)
    return status,paths


def segment_speeds(points,qx,qy):
    """Evaluate the same face interpolation used by the tracker, at midpoints."""
    mid=.5*(points[:-1]+points[1:])
    ny,nx=qx.shape[0],qx.shape[1]-1
    j=np.clip(np.floor(mid[:,0]).astype(int),0,nx-1)
    i=np.clip(np.floor(mid[:,1]).astype(int),0,ny-1)
    x,y=mid[:,0]-j,mid[:,1]-i
    return np.hypot((1-x)*qx[i,j]+x*qx[i,j+1],(1-y)*qy[i,j]+y*qy[i+1,j])


def streamline_plot(reference,pred,dx,dy,title,out,stem,*,seed_col=2,wall_margin=3.):
    ny,nx=reference[0].shape
    if not (0<seed_col<nx and 0<wall_margin<ny/2):
        raise ValueError(f"Streamline seed column and wall margin are outside the {nx} × {ny} grid.")
    fig,axs=plt.subplots(1,2,figsize=(11,3.6),sharex=True,sharey=True,layout="constrained")
    vectors=[(qx,qy) for _,qx,qy in (reference,pred)]
    # The maximum over each cell's four corners bounds the displayed speeds.
    speed_max=max(float(np.hypot(np.maximum(abs(qx[:,:-1]),abs(qx[:,1:])),
                                 np.maximum(abs(qy[:-1,:]),abs(qy[1:,:]))).max()) for qx,qy in vectors)
    norm=plt.Normalize(0,max(speed_max,1e-12))
    cmap=plt.get_cmap(FIGURE_STYLE["streamline_cmap"])
    scale=max(float(np.mean(abs(reference[1][:,0]))),1e-12)
    seeds_y=np.linspace(wall_margin,ny-wall_margin,STREAM_SEEDS)
    spacing=np.array([dx,dy])
    for ax,(qx,qy),panel in zip(axs,vectors,("FiPy","GalFNO")):
        status,paths=stream_paths(qx,qy,dx,dy,seed_col,seeds_y,scale)
        for path,state in zip(paths,status):
            points=np.asarray(path)
            physical=points*spacing
            if len(points)>1:
                segments=np.stack([physical[:-1],physical[1:]],axis=1)
                lengths=np.linalg.norm(np.diff(physical,axis=0),axis=1)
                valid=lengths>0
                speed=segment_speeds(points,qx,qy)
                lines=LineCollection(segments[valid],cmap=cmap,norm=norm,
                                     linewidths=.85,capstyle="round")
                lines.set_array(speed[valid])
                ax.add_collection(lines)
                vertices=np.r_[0.,np.cumsum(lengths)]
                total=vertices[-1]
                if total>2*min(dx,dy):
                    a,b=.5*total-.75*min(dx,dy),.5*total+.75*min(dx,dy)
                    start=[np.interp(a,vertices,physical[:,d]) for d in range(2)]
                    end=[np.interp(b,vertices,physical[:,d]) for d in range(2)]
                    k=np.clip(np.searchsorted(vertices,.5*total,side="right")-1,0,len(speed)-1)
                    ax.annotate("",end,start,arrowprops=dict(arrowstyle="-|>",lw=.85,
                                color=cmap(norm(speed[k])),mutation_scale=7,shrinkA=0,shrinkB=0))
            if state!=0:
                ax.scatter(*physical[-1],marker="x",s=15,color="#D55E00",
                           linewidths=1,clip_on=False,zorder=5)
        ax.scatter(np.full(STREAM_SEEDS,seed_col*dx),seeds_y*dy,s=5,c=".4",zorder=4)
        ax.set(xlabel=FIGURE_STYLE["x_label"],title=f"{panel} · {np.count_nonzero(status==0)}/{STREAM_SEEDS} reach east",
               aspect="equal",xlim=(0,nx*dx),ylim=(0,ny*dy))
        for spine in ax.spines.values():
            spine.set_visible(True)
    axs[0].set_ylabel(FIGURE_STYLE["y_label"])
    fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=axs,label="Discharge magnitude")
    if title:
        fig.suptitle(title)
    save(fig,out,stem)


def linear_fit(xf,yf):
    """Compute OLS from centered sums without a BLAS matrix multiplication."""
    if xf.size<2 or xf.shape!=yf.shape or not (np.isfinite(xf).all() and np.isfinite(yf).all()):
        raise ValueError("Regression requires paired finite reference and predicted values.")
    xm,ym=xf.mean(),yf.mean()
    a,b=xf-xm,yf-ym
    sxx=np.sum(np.square(a),dtype=np.float64)
    syy=np.sum(np.square(b),dtype=np.float64)
    if sxx<=0 or syy<=0:
        raise ValueError("Regression slope and R² require nonconstant fields.")
    slope=np.sum(a*b,dtype=np.float64)/sxx
    intercept=ym-slope*xm
    r2=1-np.sum(np.square(b-slope*a),dtype=np.float64)/syy
    if not np.isfinite([slope,intercept,r2]).all():
        raise ValueError("Non-finite regression result.")
    return slope,intercept,r2


def parity(ax,x,y,k):
    xf=np.asarray(x,dtype=np.float64).ravel()
    yf=np.asarray(y,dtype=np.float64).ravel()
    slope,intercept,r2=linear_fit(xf,yf)
    if not k:
        lo,hi=min(0.,xf.min(),yf.min()),max(1.,xf.max(),yf.max())
    else:
        lo=min(np.percentile(xf,.5),np.percentile(yf,.5))
        hi=max(np.percentile(xf,99.5),np.percentile(yf,99.5),lo+1e-12)
    counts,xe,ye=np.histogram2d(xf,yf,bins=85,range=((lo,hi),(lo,hi)))
    ax.pcolormesh(xe,ye,np.ma.masked_less_equal(counts.T,0),cmap="viridis",
                  norm=LogNorm(vmin=1,vmax=max(2,counts.max())),shading="flat",rasterized=True)
    ax.plot([lo,hi],[lo,hi],"--",color="0.45",lw=.85,label="1:1")
    ax.plot([lo,hi],[intercept+slope*lo,intercept+slope*hi],
            color="#D55E00",lw=.85,label="OLS")
    ax.set(xlim=(lo,hi),ylim=(lo,hi),aspect="equal")
    ax.text(.03,.97,f"slope {slope:.6f}\nfit $R^2$ {r2:.6f}",transform=ax.transAxes,
            va="top",fontsize=7,bbox=dict(facecolor="white",edgecolor="none",alpha=.86))
    return [slope,intercept,r2,len(xf),float(counts.sum()/len(xf))]


# Figure generation and command line.
def training_examples(a, index, cases):
    selected = {}
    for c in cases:
        for s in SPLITS:
            for slot, value in enumerate(getattr(a, s), 1):
                selected[c, s, slot] = (value, a.id_mode)
    if a.selection_csv:
        overrides = set()
        for row in read_rows(a.selection_csv):
            key = row["case"], row["split"], int(row["slot"])
            if key[0] in CASES and key[0] not in cases:
                continue
            if key not in selected or key in overrides:
                raise ValueError(f"Invalid or duplicate case/split/slot in --selection-csv: {key}")
            overrides.add(key)
            selected[key] = int(row["id"]), "id"
    return {key: (index.resolve(key[0], key[1], value, mode), mode, value)
            for key, (value, mode) in selected.items()}


def draw_heat(ax, fig, z, counts, title, screened):
    im = ax.imshow(z, cmap=FIGURE_STYLE["heatmap_cmap"], vmin=0, aspect="auto")
    ax.set(xticks=range(3), xticklabels=RS, yticks=range(4), yticklabels=VARS,
           xlabel=r"Cells per $\lambda$", ylabel=r"Variance of $\ln K$", title=title)
    for (i, j), v in np.ndenumerate(z):
        ax.text(j, i, f"{v:.3f}"
                # + (f"\n(n={counts[i,j]})" if screened else "")
                ,
                ha="center", va="center", 
                # linespacing=1.05,
                color="black" if im.norm(v) > .57 else "white", fontsize=9)
    fig.colorbar(im, ax=ax, label="RMS relative error (%)", shrink=.85)


def heatmaps(stats, out):
    z = np.stack([rms([stats.raw[c,i] for i in stats.kept[c]]) for c in CASES]).reshape(4,3,3)
    counts = np.asarray([len(stats.kept[c]) for c in CASES]).reshape(4,3)
    fig, axs = plt.subplots(1, 3, figsize=(12.3, 4.15), layout="constrained")
    for k, ax in enumerate(axs):
        draw_heat(ax, fig, z[:,:,k], counts, LABELS[k], stats.screened)
    fig.suptitle(f"{FIGURE_STYLE['heatmap_title']} · checkpoint {stats.summary['epoch']}")
    save(fig, out, "03_test_heatmaps_overview")
    for k, key in enumerate(KEYS):
        fig, ax = plt.subplots(figsize=(5.4,4.05), layout="constrained")
        draw_heat(ax, fig, z[:,:,k], counts, LABELS[k], stats.screened)
        save(fig, out, f"03_test_heatmap_{key}")


def distributions(stats, out):
    g = [np.stack([stats.raw[c,i] for i in stats.kept[c]]) for c in CASES]
    pos = np.arange(1, len(CASES)+1)
    rng = np.random.default_rng(42)
    jitter = [rng.uniform(-.22,.22,len(v)) for v in g]
    def panel(ax, k):
        vals = [v[:,k] for v in g]
        summaries = [dict(zip(("whislo","q1","med","q3","whishi"),
                              np.percentile(v,[5,25,50,75,95]))) for v in vals]
        ax.bxp(summaries, positions=pos, widths=.64, showfliers=False, patch_artist=True,
               boxprops={"facecolor":"#eef3f6","edgecolor":".44"},
               medianprops={"color":"#D55E00","linewidth":1.6,"zorder":4})
        ax.scatter(np.concatenate([p+j for p,j in zip(pos,jitter)]), np.concatenate(vals),
                   s=7, color="#404c59", alpha=.47, linewidths=0, zorder=3)
        ax.scatter(pos, [rms(v) for v in vals], s=25, color="#0072B2", marker="D",
                   edgecolors="white", linewidths=.4, zorder=5)
        for x in (3.5,6.5,9.5):
            ax.axvline(x, color=".8", lw=.8)
        ax.set(xticks=pos, xticklabels=[case_label(c) for c in CASES],
               title=LABELS[k], ylabel="Relative error (%)",
               xlabel=r"Variance of $\ln K$ / cells per $\lambda$")
        ax.tick_params(axis="x", labelrotation=38)
        ax.grid(axis="y", alpha=.2)
    fig, axs = plt.subplots(1,3, figsize=(15,5), layout="constrained")
    for k, ax in enumerate(axs):
        panel(ax,k)
    fig.suptitle(FIGURE_STYLE["distribution_title"])
    fig.supxlabel("Dots: individual fields · Box: Q1–Q3 · Whiskers: 5th–95th percentiles · "
                  "Orange line: median · Blue diamond: RMS", fontsize=9)
    save(fig, out, "04_test_distributions_overview")
    for k, key in enumerate(KEYS):
        fig, ax = plt.subplots(figsize=(9,4.75), layout="constrained")
        panel(ax,k)
        save(fig,out,f"04_test_distribution_{key}")


def regression(pred, stats, batch, out):
    figs = [plt.subplots(4,3,figsize=(10.5,12),layout="constrained") for _ in KEYS]
    rows = []
    for i,c in enumerate(CASES):
        keep = stats.kept[c]
        u = pred.data.cases[c][2][2]
        refs, models = [[] for _ in KEYS], [[] for _ in KEYS]
        for ids in chunks(keep,batch):
            ref, model = pred.batch(c,ids)
            for k in range(3):
                scale = 1 if k==0 else u
                refs[k].append(interior(ref[k],k)*scale)
                models[k].append(interior(model[k],k)*scale)
        for k,(fig,axs) in enumerate(figs):
            ax=axs.flat[i]
            vals = parity(ax,np.concatenate(refs[k]),np.concatenate(models[k]),k)
            rows.append((c,KEYS[k],len(keep),*vals))
            ax.set_title(f"{case_label(c)} · n={len(keep)}", fontsize=9)
            if i%3==0:
                ax.set_ylabel("GalFNO")
            if i>=9:
                ax.set_xlabel("FiPy")
        print(f"Regression: {c} ({len(keep)} test fields)", flush=True)
    for k,(fig,axs) in enumerate(figs):
        axs.flat[0].legend(loc="lower right",fontsize=7)
        fig.suptitle(f"{LABELS[k]} · {FIGURE_STYLE['regression_suffix']}")
        fig.supxlabel(r"Panels: variance of $\ln K$ / cells per $\lambda$"
                      + (" · Displayed flux ranges trimmed; fits use all retained points" if k else ""), fontsize=9)
        save(fig,out,f"07_parity_{KEYS[k]}")
    write_rows(out/"Regression.csv",
               ("case","quantity","n_fields","slope","intercept","fit_r2","n_points","fraction_in_view"),rows)


def examples(pred,index,stats,selected,out,a):
    rows = []
    stream_only = a.plots == "streamlines"
    for (c,s,slot),(i,mode,value) in selected.items():
        if s == "test" and i not in stats.kept[c]:
            print(f"Skipping IQR-excluded test example: {c}, ID {i}", flush=True)
            continue
        dx,dy,u=pred.data.cases[c][2]
        ref, model = pred.batch(c,[i])
        ref, model = ([v[0]*(1 if k==0 else u) for k,v in enumerate(arr)] for arr in (ref,model))
        field_plots(c,s,slot,index.rows[c,i],ref,model,dx,dy,out,stream_only=stream_only,
                    seed_col=a.stream_seed_col,wall_margin=a.stream_wall_margin)
        if not stream_only:
            retained = i in stats.kept[c] if s=="test" else ""
            rows.append((c,s,slot,i,index.ids[c][s].index(i)+1,mode,value,retained,
                         *(relative(ref[k],model[k],k) for k in range(3))))
        label="Streamlines" if stream_only else "Maps and streamlines"
        print(f"{label}: {c} {s}, ID {i}", flush=True)
    if not stream_only:
        write_rows(out/"Example_Selection.csv",
                   ("case","split","slot","id","split_position","input_mode","input_value","retained_in_test_aggregates",*KEYS),rows)


def main():
    p = base_parser(__doc__)
    for s in SPLITS:
        p.add_argument("--"+s,type=id_list,default=(12,64),
                       help="Two comma-separated entries, e.g. 12,64.")
    p.add_argument("--id-mode",choices=("position","id"),default="position",
                   help="Interpret --train/--validation/--test as one-based split positions (default) or actual group IDs.")
    p.add_argument("--selection-csv", type=Path, help="Overrides by actual ID; columns case,split,slot,id.")
    p.add_argument("--group", action="append",choices=CASES,help="Limit field examples to this group (repeatable). Test statistics still cover all groups.")
    p.add_argument("--plots", choices=("all","stats","regression","fields","streamlines"), default="all",
                   help="Run all figures or only the requested family; fields includes both maps and streamlines.")
    p.add_argument("--stream-seed-col",type=int,default=2,
                   help="Interior seed-face column, measured from the west boundary (default: 2).")
    p.add_argument("--stream-wall-margin",type=float,default=3,
                   help="Seed margin from north/south walls in cell heights (default: 3).")
    p.add_argument("--list-ids",action="store_true",help="Export valid IDs and split positions without plotting or loading PyTorch.")
    a=p.parse_args()
    if min(a.batch,a.threads)<1:
        p.error("Batch size and threads must be positive.")
    if any(len(getattr(a,s))!=2 for s in SPLITS):
        p.error("Supply exactly two entries for each of --train, --validation and --test.")
    if a.stream_seed_col<1 or not (np.isfinite(a.stream_wall_margin) and a.stream_wall_margin>0):
        p.error("The streamline seed column and wall margin must be positive.")
    out=a.output or a.run/("Training_Figures_All" if a.no_iqr else "Training_Figures_IQR")
    out.mkdir(parents=True,exist_ok=True)
    index=SplitIndex.load(a.run,a.dataset)
    if a.plots!="streamlines" or a.list_ids:
        index.export(out)
    if a.list_ids:
        for c in CASES:
            print(c + " · "+" · ".join(f"{s}: positions 1–{len(index.ids[c][s])}" for s in SPLITS))
        print(out / "Split_IDs.csv")
        return
    cases = tuple(dict.fromkeys(a.group or CASES))
    if a.plots in ("all","fields","streamlines"):
        selected = training_examples(a,index,cases)
        for c in cases:
            for s in SPLITS:
                if selected[c,s,1][0]==selected[c,s,2][0]:
                    p.error(f"{c} {s}: the two examples resolve to the same realization.")
    stats=load_stats(a,index)
    if a.plots!="streamlines":
        stats.export(out,index)
    if a.plots in ("all","stats"):
        heatmaps(stats,out)
        distributions(stats,out)
    if a.plots!="stats":
        pred=Predictor(a,index,stats)
        if a.plots in ("all","regression"):
            regression(pred,stats,a.batch,out)
        if a.plots in ("all","fields","streamlines"):
            examples(pred,index,stats,selected,out,a)
    print(out.resolve())


if __name__ == "__main__":
    main()
