"""Generate Supplementary Figure S2 from the full held-out test data."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
with (ROOT / 'data/S2_Full_Test_Errors.csv').open(newline='') as src:
    groups = defaultdict(list)
    for row in csv.DictReader(src):
        groups[row['case']].append(row)

variances = ('0p25', '1', '2', '3')
resolutions = (2, 4, 8)
ordered = [f'var_{v}_r{r}' for v in variances for r in resolutions]
assert set(ordered) == set(groups)
assert all(len(rows) == len({row['id'] for row in rows}) == 100
           for rows in groups.values())
assert [(key, row['id']) for key in ordered for row in groups[key] if row['id'] == '97'] == [('var_2_r4', '97')]

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.6, 'axes.titlesize': 10,
    'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
})
fig, axes = plt.subplots(3, 1, figsize=(7.1, 7.55), sharex=True)
fig.subplots_adjust(left=.125, right=.985, bottom=.14, top=.97, hspace=.36)
blue, dark, orange, red = '#0076a8', '#536475', '#be5b0d', '#a42e38'
xvals = np.arange(1, 13)
jitter = np.random.default_rng(42).uniform(-.265, .265, size=(len(ordered), 100))

for ax, (key, title) in zip(axes, [
        ('head_pct', '(a)  Head'),
        ('qx_interior_pct', r'(b)  $q_x$'),
        ('qy_interior_pct', r'(c)  $q_y$')]):
    ys = [np.array([float(row[key]) for row in groups[group]]) for group in ordered]
    ax.boxplot(ys, positions=xvals, widths=.5, whis=(5,95),
               showfliers=False, patch_artist=True,
               boxprops=dict(facecolor='#e8eef2', edgecolor=dark, linewidth=.85),
               medianprops=dict(color=orange, linewidth=1.35),
               whiskerprops=dict(color=dark, linewidth=.85),
               capprops=dict(color=dark, linewidth=.85))
    for pos, group, samples, dx in zip(xvals, ordered, ys, jitter):
        keep = np.array([row['id'] != '97' for row in groups[group]])
        ax.scatter(pos+dx[keep], samples[keep], color=dark, s=6, alpha=.43,
                   linewidths=0, zorder=3)
        if not keep.all():
            extreme = float(samples[~keep][0])
            ax.scatter(pos, extreme, s=27, marker='o', facecolor='white',
                       edgecolor=red, linewidth=1.2, zorder=5)
            ax.annotate('ID 97', (pos, extreme), xytext=(8, 0), textcoords='offset points',
                        ha='left', va='center', color=red, fontsize=8.4)
    ax.scatter(xvals, [np.sqrt(np.mean(y*y)) for y in ys], color=blue,
               edgecolor='white', linewidth=.48, marker='D', s=24, zorder=4)
    for boundary in (3.5, 6.5, 9.5):
        ax.axvline(boundary, color='#d3dce2', linewidth=.85, zorder=0)
    ax.set_ylim(0, 1.13*max(np.max(y) for y in ys))
    ax.set_title(title, loc='left', pad=4)
    ax.set_xlim(.5,12.5)
    ax.tick_params(length=3, labelsize=8.25)
    ax.grid(axis='y', color='#e2e8ec', linewidth=.65)
    ax.set_axisbelow(True)

axes[-1].set_xticks(xvals, [f"{v.replace('p', '.')}/{r}" for v in variances for r in resolutions])
axes[-1].set_xlabel(r"Prescribed variance of $\ln K$ / cells per $\lambda$", labelpad=5)
fig.supylabel('Relative error (%)', x=.035, fontsize=10)
fig.legend(handles=[
    Line2D([], [], marker='o', lw=0, color=dark, markersize=4, alpha=.65, label='Realization'),
    Patch(facecolor='#e8eef2', edgecolor=dark, label='25th–75th percentile'),
    Line2D([], [], color=orange, lw=1.35, label='Median'),
    Line2D([], [], marker='D', lw=0, color=blue, markersize=5, label='RMS'),
], loc='lower center', bbox_to_anchor=(.54,.013), frameon=False, ncol=4, columnspacing=1.4)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=ROOT / 'figures/S2_Full_Test_Error_Distributions.pdf')
output = parser.parse_args().output
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output,
            metadata={'Title':'Full held-out test error distributions', 'CreationDate':None})
