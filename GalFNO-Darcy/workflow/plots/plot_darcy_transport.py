#!/usr/bin/env python3
"""Standalone BTC and paired transport plots for the 12-group Darcy manuscript.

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
TIME_LABEL = r"Dimensionless time $\tau=tU/\lambda$"

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import inspect
import multiprocessing as mp
from textwrap import dedent
from matplotlib import patheffects


MODELS = ("FiPy", "GalFNO")
COLORS = ("#252525", "#0072B2")
STYLES = ("-", "--")

# Figure settings: safe to edit without invalidating the particle cache.
FIGURE_STYLE = {
    "group_window": 6.0,        # displayed window in reference travel times, converted to tau
    "pooled_window": 4.0,       # times the largest group factor, capped at common support
    "btc_ylim": (0, 103),        # cumulative arrival, percent
    "pair_group_ylim": None,     # None = common symmetric limits; e.g. (-5, 5)
    "dpi": 240,
    "individual_title": "Individual test BTCs",
    "pooled_btc_title": "Pooled ensemble breakthrough",
    "group_btc_title": "Ensemble breakthrough by design group",
    "pooled_error_title": "GalFNO − FiPy · paired BTC differences pooled across 12 groups",
    "group_error_title": "GalFNO − FiPy · paired BTC differences by group",
    "pathlines_title": "Matched pathlines and breakthrough",
    "cdf_title": "Empirical field-error distributions",
}

# Same numeric code as the original bundled transport script. Matching these
# sources preserves the old cache key even if titles or axis limits are edited.
_ORIGINAL_TRACKER_FILE = "1cb267961ee6741add03b6d1c0ff76b75335130abc49bf39b7e7a43498105b6d"
_ORIGINAL_TRANSPORT_FILE = "5fd74c426921612ccca0143320adb90c883079ab676837abe75b3fbcce4b50d9"
_ORIGINAL_TRACKING_CODE = "4ad92a7b992b7bd3e82b3cfcca5c7f461ca2fda8440489d647c79e9e30d71848"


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


def quantile_injected(arrivals,n,p,factor=1.):
    """First time the ECDF reaches p of injected particles, or missing."""
    index=int(np.ceil(p*n))-1
    return float(arrivals[index])*factor if index<len(arrivals) else None


def arrivals_of(result):
    t,s=result
    return np.sort(t[s==0])


def comparison(results,n):
    a,b=map(arrivals_of,results)
    knots=np.unique(np.r_[0.,a,b])
    f=np.searchsorted(a,knots,side="right")/n
    g=np.searchsorted(b,knots,side="right")/n
    return 100*float(np.max(np.abs(f-g)))


# Figure generation and command line.
def qualified_id(text):
    try:
        case, value = text.split(":")
        i = int(value)
        if case in CASES and i > 0:
            return case, i
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use CASE:ID, e.g. var_2_r4:97.")


def release_y(a, n):
    return a.y_min + (np.arange(n)+.5)*(a.y_max-a.y_min)/n


def choose_examples(a, index, stats):
    gallery, paths = {}, []
    if a.btc:
        for slot, position in enumerate(a.btc, 1):
            for c in CASES:
                i = index.resolve(c,"test",position,"position")
                gallery[slot,c] = i
    if a.btc_selection_csv:
        seen=set()
        for row in read_rows(a.btc_selection_csv):
            if row["split"] != "test":
                continue
            c,slot,i=row["case"],int(row["slot"]),int(row["id"])
            if (slot,c) not in gallery or (slot,c) in seen:
                raise ValueError(f"Invalid or duplicate test example in --btc-selection-csv: {c}, slot {slot}.")
            seen.add((slot,c))
            gallery[slot,c]=index.resolve(c,"test",i,"id")
    for c in CASES:
        values=[i for (_,case),i in gallery.items() if c==case]
        if len(values)!=len(set(values)):
            raise ValueError(f"{c}: BTC gallery examples resolve to repeated IDs.")
    if a.paths:
        for c,i in a.paths:
            i = index.resolve(c,"test",i,"id")
            if a.plots == "manuscript" and i not in stats.kept[c]:
                raise ValueError(f"{c} ID {i} was excluded by the selected IQR screen.")
            paths.append((c,i))
    else:
        # Draw across heterogeneity levels without looking at field or BTC errors.
        rng = np.random.default_rng(a.seed)
        for group_choices in (CASES[:6], CASES[6:9], CASES[9:]):
            c = str(rng.choice(group_choices))
            ids = index.ids[c]["test"]
            i = int(rng.choice(ids))
            if a.plots == "manuscript" and i not in stats.kept[c]:
                i = int(rng.choice(stats.kept[c]))
            paths.append((c,i))
    return gallery, paths


def track_pair(task):
    i, ref, model, dx, dy, a = task
    release = release_y(a,a.particles)
    result = [track(qx,qy,dx,dy,a.release_col,a.collect_col,release,a.horizon,a.max_crossings)
              for qx,qy in (ref,model)]
    return i,np.stack([r[0] for r in result]),np.stack([r[1] for r in result])


def cache_key(a, index, summary):
    h = hashlib.sha256()
    for path in (a.run/"Model_best.pth", a.run/"Test_Metrics.csv", index.source):
        h.update(digest(path).encode())
    funcs=(face_time,advance,track,release_y,track_pair,digest,interior,relative,
           Predictor.__init__,Predictor.batch)
    sources="\n".join(dedent(inspect.getsource(f)).strip() for f in funcs)
    numeric_code=hashlib.sha256(sources.encode()).hexdigest()
    if numeric_code==_ORIGINAL_TRACKING_CODE:
        h.update(_ORIGINAL_TRACKER_FILE.encode())
        h.update(_ORIGINAL_TRANSPORT_FILE.encode())
    else:
        h.update(f"standalone-tracking/v1:{numeric_code}".encode())
    source = a.run if (a.run/"train_darcy_manuscript.py").is_file() else a.run.parent.parent
    h.update(digest(source/"train_darcy_manuscript.py").encode())
    for file in ("hrvoje_wavelet.py", "tube_faces.py"):
        code = source/file
        if code.is_file():
            h.update(digest(code).encode())
    h.update(json.dumps([a.device,a.batch,a.particles,a.release_col,a.collect_col,
                         a.y_min,a.y_max,a.horizon,a.max_crossings]).encode())
    for c in CASES:
        d = a.dataset/c
        inputs = [d/f"{v}.npy" for v in ("Inputs","Head","Qx","Qy")]
        inputs.append(d/"Dataset_Metadata.json")
        e = summary["geometry_epoch"]
        if e:
            inputs.append(a.run/f"Geometry_{e:03d}"/f"{c}.npy")
        for path in inputs:
            stat = path.stat()
            h.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return h.hexdigest()[:20]


def evaluate_case(a, pred, case, ids, cache, pool):
    dest = cache/f"{case}.npz"
    results = {}
    if dest.is_file():
        with np.load(dest,allow_pickle=False) as z:
            results = {int(i): (t,s) for i,t,s in zip(z["ids"],z["time"],z["status"])}
    new = [i for i in ids if i not in results]
    dx,dy,_ = pred.data.cases[case][2]
    for ind in chunks(new, max(a.workers*2,a.batch)):
        tasks = []
        for part in chunks(ind,a.batch):
            ref,pre = pred.batch(case,part)
            tasks.extend((i,(ref[1][j],ref[2][j]),(pre[1][j],pre[2][j]),dx,dy,a)
                         for j,i in enumerate(part))
        for i,t,s in (pool.map(track_pair,tasks) if pool else map(track_pair,tasks)):
            results[i] = t,s
    if new:
        tmp = dest.with_name(dest.stem+".partial.npz")
        np.savez_compressed(tmp,ids=np.asarray(list(results)),
                            time=np.stack([r[0] for r in results.values()]),
                            status=np.stack([r[1] for r in results.values()]))
        tmp.replace(dest)
    print(f"Transport: {case}, {len(ids)} test fields ({len(new)} newly tracked)",flush=True)
    return {i: results[i] for i in ids}


def curves_on_grid(result, grid, n):
    time, state = result
    return np.stack([100*np.searchsorted(arrivals_of((t,s)),grid,side="right")/n
                     for t,s in zip(time,state)])


def tau_factor(a, dx, lambda_integral):
    """Convert the cache's t/t_ref values to t U/lambda."""
    return a.porosity * (a.collect_col-a.release_col) * dx / lambda_integral


def tau_limit(a, cutoff, default, *, example=False):
    override = a.example_xlim if example and a.example_xlim is not None else a.btc_xmax
    return min(cutoff, default if override is None else override)


def btc_panel(ax, result, a, factor, *, legend=True):
    time,state=result
    for model,color,style,t,s in zip(MODELS,COLORS,STYLES,time,state):
        a_times=arrivals_of((t,s))
        ax.step(np.r_[0.,a_times,a.horizon]*factor,
                np.r_[0.,np.arange(1,len(a_times)+1),len(a_times)]*100/a.particles,
                where="post", color=color, linestyle=style, lw=1.25,
                label=model)
    ax.set(xlim=(0,tau_limit(a,a.horizon*factor,FIGURE_STYLE["group_window"]*factor,example=True)),
           ylim=FIGURE_STYLE["btc_ylim"])
    ax.grid(alpha=.22)
    if legend:
        ax.legend(loc="lower right",fontsize=7)


def draw_gallery(gallery, arrivals, factors, a, out):
    for slot in range(1,len(a.btc)+1):
        fig,axs=plt.subplots(4,3,figsize=(11.6,10.2),sharex="col",sharey=True,layout="constrained")
        for c,ax in zip(CASES,axs.flat):
            i=gallery[slot,c]
            btc_panel(ax,arrivals[c,i],a,factors[c])
            ax.set_title(f"{case_label(c)} · ID {i}",fontsize=9)
        tag = f"example {slot}" if a.btc_selection_csv else f"split position {a.btc[slot-1]}"
        fig.suptitle(f"{FIGURE_STYLE['individual_title']} · {tag}")
        fig.supxlabel(TIME_LABEL,fontsize=10)
        fig.supylabel("Cumulative arrival (% of injected particles)",fontsize=10)
        save(fig,out,f"01_BTC_Example_{slot:02d}")


def summarize(cube):
    mean = cube.mean(axis=0)
    low,high = np.percentile(cube,[5,95],axis=0)
    paired = cube[:,1,:]-cube[:,0,:]
    pl,ph = np.percentile(paired,[5,95],axis=0)
    return mean,low,high,paired.mean(axis=0),pl,ph


def ensemble_panel(ax, grid, summary, xlim, *, legend=True):
    mean,low,high,*_ = summary
    for k,(name,col,ls) in enumerate(zip(MODELS,COLORS,STYLES)):
        ax.fill_between(grid,low[k],high[k],color=col,alpha=.16,lw=0)
        ax.plot(grid,low[k],color=col,ls=ls,lw=.45,alpha=.48)
        ax.plot(grid,high[k],color=col,ls=ls,lw=.45,alpha=.48)
        ax.plot(grid,mean[k],color=col,ls=ls,lw=1.55,label=name)
    if legend:
        ax.legend(loc="lower right",fontsize=8)
    ax.set(xlim=(0,xlim),ylim=FIGURE_STYLE["btc_ylim"])
    ax.grid(alpha=.22)


def paired_panel(ax,grid,summary,xlim,*,mean=True,band=True):
    _,_,_,mid,lo,hi=summary
    if band:
        ax.fill_between(grid,lo,hi,color=COLORS[1],alpha=.20,lw=0)
        ax.plot(grid,lo,color=COLORS[1],alpha=.65,lw=.60)
        ax.plot(grid,hi,color=COLORS[1],alpha=.65,lw=.60)
    ax.axhline(0,color=".25",lw=.65)
    if mean:
        ax.plot(grid,mid,color=COLORS[1],lw=1.15)
    ax.set_xlim(0,xlim)
    ax.grid(alpha=.22)


def draw_paired_detail(grid,summary,xlim,out,title,stem):
    fig,axs=plt.subplots(2,1,figsize=(8.4,6),sharex=True,layout="constrained")
    paired_panel(axs[0],grid,summary,xlim,band=False)
    paired_panel(axs[1],grid,summary,xlim,mean=False)
    axs[0].set(title="Mean paired difference",ylabel="Mean difference (pp)")
    axs[1].set(title="Paired differences",ylabel="Difference (pp)",xlabel=TIME_LABEL)
    visible=grid<=xlim
    for ax,series in zip(axs,((summary[3],),(summary[4],summary[5]))):
        vals=np.concatenate([np.array([0.]),*[x[visible] for x in series]])
        lo,hi=float(vals.min()),float(vals.max())
        pad=max(.06*(hi-lo),.005)
        ax.set_ylim(lo-pad,hi+pad)
    fig.suptitle(title)
    save(fig,out,stem)


def draw_ensembles(cubes, pooled_cube, grids, common_tau, factors, a, out):
    pooled=summarize(pooled_cube)
    pooled_xlim=tau_limit(a,common_tau[-1],FIGURE_STYLE["pooled_window"]*max(factors.values()))
    fig,ax=plt.subplots(figsize=(8.4,3.1),layout="constrained")
    ensemble_panel(ax,common_tau,pooled,pooled_xlim)
    ax.set(title=FIGURE_STYLE["pooled_btc_title"],xlabel=TIME_LABEL,ylabel="Cumulative arrival (%)")
    save(fig,out,"02_Ensemble_BTC")

    by_case={c:summarize(cubes[c]) for c in CASES}
    xlims={c:tau_limit(a,grids[c][-1],FIGURE_STYLE["group_window"]*factors[c]) for c in CASES}
    peak=max(float(np.abs(y[grids[c]<=xlims[c]]).max())
             for c in CASES for y in by_case[c][3:])
    ylim=FIGURE_STYLE["pair_group_ylim"] or (-max(.01,1.08*peak),max(.01,1.08*peak))

    for paired,title,stem,ylabel in (
        (False,"group_btc_title","02_Ensemble_BTC_By_Group","Cumulative arrival (%)"),
        (True,"group_error_title","03_BTC_Paired_Error_By_Group","GalFNO − FiPy (pp)"),
    ):
        fig,axs=plt.subplots(4,3,figsize=(11.6,9.8),sharex="col",sharey=True,layout="constrained")
        for c,ax in zip(CASES,axs.flat):
            if paired:
                paired_panel(ax,grids[c],by_case[c],xlims[c])
                ax.set_ylim(ylim)
            else:
                ensemble_panel(ax,grids[c],by_case[c],xlims[c],legend=c==CASES[0])
            ax.set_title(case_label(c),fontsize=9)
        fig.suptitle(FIGURE_STYLE[title])
        fig.supxlabel(TIME_LABEL,fontsize=10)
        fig.supylabel(ylabel,fontsize=10)
        save(fig,out,stem)

    draw_paired_detail(common_tau,pooled,pooled_xlim,out,FIGURE_STYLE["pooled_error_title"],
                       "03_BTC_Paired_Error")
    for c in a.paired_case:
        draw_paired_detail(grids[c],by_case[c],xlims[c],out,
                           f"GalFNO − FiPy · {case_label(c)}",f"03_BTC_Paired_Error_{c}")
    if a.plots == "manuscript":
        from plot_darcy_transport_panels import group_comparison
        group_comparison(CASES, VARS, RS, grids, by_case, xlims, ylim,
                         ensemble_panel, paired_panel, TIME_LABEL, save, out)

    write_rows(out/"Ensemble_BTC.csv",(
        "case","n_fields","tau","fipy_mean_pct","fipy_p05_pct","fipy_p95_pct",
        "galfno_mean_pct","galfno_p05_pct","galfno_p95_pct","paired_mean_pp","paired_p05_pp","paired_p95_pp"),
        ((c,n,*row)
         for c,n,grid,(m,l,h,pm,pl,ph) in
             [("pooled",len(pooled_cube),common_tau,pooled)]+
             [(c,len(cubes[c]),grids[c],by_case[c]) for c in CASES]
         for row in zip(grid,m[0],l[0],h[0],m[1],l[1],h[1],pm,pl,ph)))


def draw_cdf(stats,out):
    err=np.stack([stats.raw[c,i] for c in CASES for i in stats.kept[c]])
    fig,axs=plt.subplots(1,3,figsize=(11,2.55),sharey=True,layout="constrained")
    rows=[]
    for k,ax in enumerate(axs):
        x=np.sort(err[:,k])
        ax.step(np.r_[0,x],np.arange(len(x)+1)*100/len(x),where="post",color=COLORS[1],lw=1.55)
        med,p95=np.percentile(x,[50,95])
        ax.axvline(med,c=".33",ls="--",lw=.8)
        ax.axvline(p95,c=".33",ls=":",lw=.8)
        ax.set(title=LABELS[k],xlabel="Relative field error (%)",xlim=(0,max(float(x[-1])*1.04,1e-3)))
        ax.grid(alpha=.22)
        rows.extend((KEYS[k],float(v),100*n/len(x)) for n,v in enumerate(x,1))
    axs[0].set_ylabel("Realizations at or below error (%)")
    fig.suptitle(FIGURE_STYLE["cdf_title"])
    save(fig,out,"04_Field_Error_CDF")
    write_rows(out/"Field_Error_CDF.csv",("target","relative_error_pct","empirical_cdf_pct"),rows)


def draw_paths(paths, arrivals, pred, index, factors, a, out):
    fig,axs=plt.subplots(3,3,figsize=(11,6.2),layout="constrained",
                         gridspec_kw={"width_ratios":[1,1,.96]})
    release=release_y(a,a.path_particles)
    for row,(c,i) in enumerate(paths):
        ref,pre=pred.batch(c,[i])
        dx,dy,_=pred.data.cases[c][2]
        d=a.dataset/c
        y_path=d/"Y.npy"
        if y_path.is_file():
            field=np.load(y_path,mmap_mode="r",allow_pickle=False)[index.rows[c,i]]
        else:
            field=pred.data.cases[c][1]["Inputs"][index.rows[c,i],0]
        meta=json.loads((d/"Dataset_Metadata.json").read_text())
        scale=float(meta["lambda_integral_scale"])
        sx,sy=dx/scale,dy/scale
        ny,nx=field.shape
        for j,(values,name) in enumerate(zip((ref,pre),MODELS)):
            ax=axs[row,j]
            im=ax.imshow(field,origin="lower",extent=(0,nx*sx,0,ny*sy),interpolation="nearest",
                         cmap="viridis",aspect="equal")
            _,_,lines=track(values[1][0],values[2][0],dx,dy,a.release_col,a.collect_col,
                            release,a.horizon,a.max_crossings,save_paths=True)
            for line in lines:
                p=np.asarray(line)
                ax.plot(p[:,0]*sx,p[:,1]*sy,c="white",lw=.68,
                        path_effects=[patheffects.withStroke(linewidth=1.25,foreground="#29333d")])
            for col in (a.release_col,a.collect_col):
                ax.axvline(col*sx,color="#f7b482",ls="--",lw=.9)
            ax.set(xlim=(0,nx*sx),ylim=(0,ny*sy))
            if row == 0:
                ax.set_title(name)
        axs[row,0].set_ylabel(r"$y/\lambda$")
        fig.colorbar(im,ax=list(axs[row,:2]),label=r"$\ln K$",shrink=.63)
        btc_panel(axs[row,2],arrivals[c,i],a,factors[c],legend=(row==0))
        axs[row,2].set_title(f"{case_label(c)} · ID {i}",fontsize=9)
        axs[row,2].set_ylabel("Cumulative arrival (%)")
    for ax in axs[-1,:2]:
        ax.set_xlabel(r"$x/\lambda$")
    axs[-1,2].set_xlabel(TIME_LABEL)
    fig.suptitle(FIGURE_STYLE["pathlines_title"])
    save(fig,out,"05_Matched_Pathlines_and_BTC")


def parse_args():
    p=base_parser(__doc__)
    p.add_argument("--btc",type=id_list,default=(12,64),
                   help="Test split positions for the individual BTC galleries; applied to each group.")
    p.add_argument("--btc-selection-csv",type=Path,
                   help="Use exact test IDs from the training Example_Selection.csv or a case,split,slot,id override CSV.")
    p.add_argument("--paths",type=qualified_id,nargs=3,metavar="CASE:ID",
                   help="Three exact held-out case/ID pairs. Default: seeded draws at low, moderate and high variance.")
    p.add_argument("--seed",type=int,default=2701,help="Seed for the default pathline sample.")
    p.add_argument("--plots",choices=("all","examples","ensemble","cdf","manuscript"),default="all")
    p.add_argument("--particles",type=int,default=5000)
    p.add_argument("--path-particles",type=int,default=24)
    p.add_argument("--release-col",type=int,default=16)
    p.add_argument("--collect-col",type=int,default=112)
    p.add_argument("--y-min",type=float,default=16.)
    p.add_argument("--y-max",type=float,default=48.)
    p.add_argument("--porosity",type=float,default=1.)
    p.add_argument("--horizon",type=float,default=20.,help="Tracking cutoff in legacy t/t_ref units; unchanged for cache reuse.")
    p.add_argument("--btc-xmax",type=float,metavar="TAU",
                   help="Right edge in tau=tU/lambda (clipped to available support).")
    p.add_argument("--example-xlim",type=float,metavar="TAU",
                   help="Override the displayed tau window for example BTCs.")
    p.add_argument("--paired-case",action="append",choices=CASES,default=[],
                   help="Also save a detailed paired-error figure for this group (repeatable; all/ensemble mode).")
    p.add_argument("--max-crossings",type=int,default=10000)
    p.add_argument("--time-points",type=int,default=1001)
    p.add_argument("--workers",type=int,default=1,help="Parallel particle-tracking workers.")
    p.add_argument("--cache-dir",type=Path, help="Share tracked fields across figure output folders or screening variants.")
    a=p.parse_args()
    if (min(a.particles,a.path_particles,a.max_crossings,a.batch,a.threads,a.workers)<1
        or a.time_points<2 or a.seed<0 or not np.isfinite([a.horizon,a.y_min,a.y_max,a.porosity]).all()
        or not (0<a.porosity<=1 and a.horizon>0 and 0<=a.y_min<a.y_max)
        or not (0<a.release_col<a.collect_col)):
        p.error("Invalid particle count, seed, cutoff, porosity, release/collection coordinates, or worker count.")
    for name in ("btc_xmax","example_xlim"):
        val = getattr(a,name)
        if val is not None and (not np.isfinite(val) or val<=0):
            p.error(f"--{name.replace('_','-')} must be finite and positive.")
    if a.paired_case and a.plots not in ("all","ensemble","manuscript"):
        p.error("--paired-case requires --plots all, ensemble or manuscript.")
    a.paired_case=tuple(dict.fromkeys(a.paired_case))
    if a.plots == "manuscript":
        from importlib.util import find_spec
        if find_spec("fitz") is None:
            p.error("--plots manuscript requires PyMuPDF (python3 -m pip install PyMuPDF).")
        if a.btc_selection_csv is not None:
            p.error("--plots manuscript uses --paths for its three examples.")
    if a.paths and len(set(a.paths))!=3:
        p.error("--paths must contain three distinct case/ID pairs.")
    return a


def main():
    a=parse_args()
    out=a.output or a.run/("Transport_Figures_All" if a.no_iqr else "Transport_Figures_IQR")
    out.mkdir(parents=True,exist_ok=True)
    index=SplitIndex.load(a.run,a.dataset)
    stats=load_stats(a,index)
    stats.export(out,index)
    if a.plots in ("all","cdf","manuscript"):
        draw_cdf(stats,out)
    if a.plots=="cdf":
        return
    ensemble=a.plots in ("all","ensemble","manuscript")
    examples=a.plots in ("all","examples","manuscript")
    if a.plots=="manuscript":
        a.btc=()
    gallery,paths=choose_examples(a,index,stats) if examples else ({},[])
    pred=Predictor(a,index,stats)
    cache=(a.cache_dir or out/"Particle_cache")/cache_key(a,index,stats.summary)
    cache.mkdir(parents=True,exist_ok=True)
    grid=np.linspace(0,a.horizon,a.time_points)
    factors = {}
    for c in CASES:
        dx, _, _ = pred.data.cases[c][2]
        meta = json.loads((a.dataset/c/"Dataset_Metadata.json").read_text())
        lam = float(meta["lambda_integral_scale"])
        if not np.isfinite(lam) or lam<=0:
            raise ValueError(f"{c}: invalid integral correlation length")
        factors[c]=tau_factor(a,dx,lam)
    grids={c:grid*factors[c] for c in CASES}
    # Stop pooling at the earliest group cutoff. Re-evaluate the empirical
    # CDF for every field on the common tau grid before averaging/quantiles.
    common_tau = np.linspace(0,min(a.horizon*f for f in factors.values()),a.time_points)
    arrivals, cubes, pooled_parts, rows, references = {}, {}, [], [], []
    pool_cm=ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context("spawn")) if a.workers>1 else nullcontext()
    with pool_cm as pool:
        for c in CASES:
            needed={i for (slot,g),i in gallery.items() if c==g} | {i for g,i in paths if g==c}
            ids=[i for i in index.ids[c]["test"] if i in needed or (ensemble and i in stats.kept[c])]
            if not ids:
                continue
            _,arr,(dx,dy,u)=pred.data.cases[c]
            ny,nx=arr["Head"].shape[-2:]
            if not (a.collect_col<nx and a.y_max<=ny):
                raise ValueError(f"Release line or collection face lies outside the grid for {c}.")
            time_ref=a.porosity*(a.collect_col-a.release_col)*dx/u
            references.append((c,dx,dy,u,time_ref,factors[c],grids[c][-1],len(ids),len(stats.kept[c])))
            results=evaluate_case(a,pred,c,ids,cache,pool)
            if ensemble:
                cubes[c]=np.stack([curves_on_grid(results[i],grid,a.particles) for i in stats.kept[c]])
                pooled_parts.append(np.stack([curves_on_grid(results[i],common_tau/factors[c],a.particles)
                                              for i in stats.kept[c]]))
            for i,(t,s) in results.items():
                if i in needed:
                    arrivals[c,i]=t,s
                delta=comparison(tuple(zip(t,s)),a.particles)
                for model,ti,si in zip(MODELS,t,s):
                    ar=arrivals_of((ti,si))
                    counts=np.bincount(si,minlength=len(STATES))
                    rows.append((c,i,i in stats.kept[c],model,time_ref,*counts,100*len(ar)/a.particles,
                                 *(quantile_injected(ar,a.particles,p,factors[c]) for p in (.1,.5,.9)),delta))
    write_rows(out/"Transport_Groups.csv",("case","dx","dy","U","t_ref_model_time","tau_per_reference_time","tracking_cutoff_tau","n_tracked","n_retained"),references)
    write_rows(out/"BTC_Field_Metrics.csv",("case","id","retained_in_test_aggregates","model","t_ref_model_time",
                *STATES,"recovery_pct","tau10","tau50","tau90","max_paired_gap_pp"),rows)
    if ensemble:
        draw_ensembles(cubes,np.concatenate(pooled_parts),grids,common_tau,factors,a,out)
    if examples:
        draw_gallery(gallery,arrivals,factors,a,out)
        draw_paths(paths,arrivals,pred,index,factors,a,out)
        selected=[("btc_gallery",slot,c,i) for (slot,c),i in gallery.items()]
        selected.extend(("pathline",slot,c,i) for slot,(c,i) in enumerate(paths,1))
        write_rows(out/"Transport_Example_Selection.csv",
                   ("figure","slot","case","id","split_position","retained_in_test_aggregates"),
                   ((kind,slot,c,i,index.ids[c]["test"].index(i)+1,i in stats.kept[c])
                    for kind,slot,c,i in selected))
    meta={k:getattr(a,k) for k in ("particles","path_particles","release_col","collect_col",
                                   "y_min","y_max","porosity","horizon","time_points",
                                   "max_crossings","seed","example_xlim","btc_xmax","paired_case")}
    meta.update(checkpoint_epoch=stats.summary["epoch"],geometry_epoch=stats.summary["geometry_epoch"],
                mode=a.plots, plotted_time="tau=t*U/lambda",
                pooled_cutoff_tau=float(common_tau[-1]) if ensemble else None,
                pooled_weighting="equal weight per retained test realization",
                reference_time="effective porosity times release-to-collection distance divided by group U",
                arrival_event="first eastward crossing at the collection face",
                denominator="all injected particles", screening=stats.description(),
                example_selection=("explicit group/ID pairs" if a.paths else
                                   "seeded draws from low (0.25 or 1), moderate (2), and high (3) variance groups"))
    if a.plots=="manuscript":
        from plot_darcy_transport_panels import overview
        overview(out)
    (out/"Transport_Setup.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(out.resolve())


if __name__ == "__main__":
    main()
