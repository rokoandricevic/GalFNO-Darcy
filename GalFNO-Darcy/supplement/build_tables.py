"""Generate the LaTeX table bodies from the included numerical summaries."""
import csv
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
cols = ('head_relative_rms_pct', 'qx_interior_relative_rms_pct', 'qy_interior_relative_rms_pct')


def read(name):
    with (root / 'data' / name).open(newline='') as file:
        return list(csv.DictReader(file))


def cells(row):
    return [f'{float(row[col]):.3f}' for col in cols]


def write(name, top, rows):
    (root / name).write_text('\n'.join([*top, *rows, r'\bottomrule', r'\end{tabular}', '']))


def line(items):
    return ' & '.join(items) + r' \\'


rows_a = read('S1_Experiment_A_Exploratory_Retraces.csv')
assert [row['updates'] for row in rows_a] == list('0123')
assert {row['n_fields'] for row in rows_a} == {'100'}
a = []
for row in rows_a:
    scores = cells(row)
    if row['updates'] == '2':
        scores = [r'\textbf{' + s + '}' for s in scores]
    a.append(line([row['updates'], *scores]))
write('table_s1.tex', [
    r'\begin{tabular}{@{}lrrr@{}}', r'\toprule',
    line(['Geometry updates', 'Head', r'$q_x$', r'$q_y$']), r'\midrule',
], a)

groups = defaultdict(dict)
for row in read('S2_Geometry_Updates_By_Group.csv'):
    case = row['case']
    update = int(row['updates'])
    assert row['n_fields'] == '20' and update not in groups[case]
    groups[case][update] = row
assert len(groups) == 12 and all(set(group) == {0, 1, 2} for group in groups.values())
b = []
for v_i, varn in enumerate(['0p25', '1', '2', '3']):
    if v_i:
        b.append(r'\addlinespace[3pt]')
    for r in (2, 4, 8):
        scores = [s for update in range(3) for s in cells(groups[f'var_{varn}_r{r}'][update])]
        b.append(line([varn.replace('p','.') + '/' + str(r), *scores]))
write('table_s2.tex', [
    r'\small', r'\setlength{\tabcolsep}{6pt}', r'\begin{tabular}{@{}lrrr@{\hspace{12pt}}rrr@{\hspace{12pt}}rrr@{}}',
    r'\toprule',
    line(['', r'\multicolumn{3}{c}{0 updates}', r'\multicolumn{3}{c}{1 update}', r'\multicolumn{3}{c}{2 updates}']),
    r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}',
    line(['Group', *(['Head', r'$q_x$', r'$q_y$'] * 3)]), r'\midrule',
], b)
