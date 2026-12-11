"""Shared split, checkpoint, and realization-level screening for manuscript plots."""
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


def case_label(case):
    i, j = divmod(CASES.index(case), len(RS))
    return f"{VARS[i]} / {RS[j]}"


def save(fig, out, stem):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=240, bbox_inches="tight")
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
