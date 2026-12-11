#!/usr/bin/env python3
"""Verify the numerical archive and redraw the data-backed manuscript panels."""
from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'archive/data'
VARS = ('0.25', '1', '2', '3')
R = (2, 4, 8)
CASES = [f"var_{v.replace('.', 'p')}_r{r}" for v in VARS for r in R]
COLS = ('head_pct', 'qx_interior_pct', 'qy_interior_pct')
LONG = ('head_relative_rms_pct','qx_interior_relative_rms_pct','qy_interior_relative_rms_pct')
TITLES = ('Head', r'$q_x$', r'$q_y$')
HASHES = {
    'Manuscript_Splits.csv': '46e9380ad600b6ef4ca73778a7bca2b5331b6dc85003e0ad04907635845bb3d5',
    'Experiment_A_Splits.csv': '204b2432a8a17e36333742dbca9ac0b11f43919dfcecd143afcb2ab798bea77c',
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(name):
    with (DATA / name).open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def read(name):
    return json.loads((DATA / name).read_text())


def vals(rows, cols):
    return np.array([[float(row[k]) for k in cols] for row in rows])


def rms(x):
    return np.sqrt(np.mean(np.square(x), axis=0))


def numerics():
    for name, expected in HASHES.items():
        check(hashlib.sha256((DATA / name).read_bytes()).hexdigest() == expected,
              f'Unexpected split file: {name}')
    splits = csv_rows('Manuscript_Splits.csv')
    explor = csv_rows('Exploratory_4_5_Splits.csv')
    a = csv_rows('Experiment_A_Splits.csv')
    held = {(z['case'], z['id']) for z in splits if z['split'] == 'test'}
    check(len(splits) == 30_000 and len(held) == 1_200 and len(explor) == len(a) == 100
          and len({z['gstools_seed'] for z in splits + explor + a}) == 30_200,
          'Invalid original or Experiment A cohort')
    metrics = csv_rows('Original_Holdout_Metrics.csv')
    check(len(metrics) == 1200 and {(z['case'], z['id']) for z in metrics} == held,
          'Held-out rows do not match split')
    summary = read('Training_Summary.json')
    check((summary['epoch'], summary['geometry_epoch']) == (239, 150), 'Wrong training run')
    check(np.allclose(rms(vals(metrics, COLS)), summary['test_rms'], atol=1e-5), 'Table 4 RMS mismatch')
    heat = np.array([rms(vals([m for m in metrics if m['case'] == c], COLS)) for c in CASES])
    check(np.allclose(heat, [summary['test_group_rms'][c] for c in CASES], atol=1e-5),
          'Figure 4 group RMS mismatch')
    retrace = csv_rows('Retrace_Metrics.csv')
    expected_seeds = {z['gstools_seed'] for z in explor}
    check(len(retrace)==400 and all({z['gstools_seed'] for z in retrace if z['retraces']==str(i)}
                                  ==expected_seeds for i in range(4)), 'Retrace cohort mismatch')
    rt = np.array([rms(vals([z for z in retrace if int(z['retraces'])==i], COLS)) for i in range(4)])
    check(np.allclose(rt, [z['rms_pct'] for z in read('Exploratory_4_5_Summary.json')['scores']]),
          'Table S1 RMS mismatch')
    independent = csv_rows('Group_Metrics.csv')
    check(len(independent)==36 and {(z['case'], int(z['updates'])) for z in independent}==
          {(c,i) for c in CASES for i in range(3)} and all(z['n_fields']=='20' for z in independent),
          'Table S2 cohort mismatch')
    pooled = np.array([rms(vals([z for z in independent if int(z['updates'])==i], LONG)) for i in range(3)])
    check(np.allclose(pooled, vals(csv_rows('Table_Independent.csv'), LONG), atol=1e-6),
          'Table 5B RMS mismatch')
    with np.load(DATA/'Experiment_A_BTC.npz', allow_pickle=False) as z:
        time, curves = z['time_over_tref'], z['cumulative_arrival_pct']
        check(set(z['ids'].astype(str))=={row['id'] for row in a}, 'Wrong BTC cohort')
    check(curves.shape==(100,2,len(time)) and np.all(np.diff(curves,axis=2)>=-1e-9),
          'Invalid archived cumulative arrival curves')
    diff = curves[:,1]-curves[:,0]
    gap = np.max(np.abs(diff.mean(axis=0)))
    check(abs(gap-1.1786)<1e-6, 'Figure 9 mean BTC difference mismatch')
    refinement = csv_rows('Paired_Field_Errors.csv')
    b = read('Refinement_Summary.json')
    check(len(refinement)==180 and len({z['test_C_id'] for z in refinement})==20, 'B pair count')
    for stage in b['stages']:
        for grid in ('coarse','fine'):
            errors = np.array([rms([float(z[f'{grid}_error_pct']) for z in refinement
                                    if int(z['retraces'])==stage['retraces'] and z['variable']==k]) for k in COLS])
            check(np.allclose(errors,stage[f'{grid}_rms_pct']), f'B {grid} RMS mismatch')
    print(f"Verified 30,000 original split records, all 1,200 held-out errors, the 240-field "
          f"independent update test, Experiment A (maximum mean BTC difference {gap:.4f} points), "
          f"and all 20 Experiment B refinement pairs.")
    return heat, time, curves


def make_plots(heat, time, curves, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    plt.rcParams.update({'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    out.mkdir(parents=True, exist_ok=True)

    def save(fig,name):
        fig.savefig(out/f'{name}.pdf', bbox_inches='tight')
        plt.close(fig)

    def heatmaps(values, name, label, decimals):
        fig, ax = plt.subplots(1,3,figsize=(10,3.2),layout='constrained')
        common=Normalize(0,100) if 'Reduction' in label else None
        for i, (axis,title) in enumerate(zip(ax,TITLES)):
            matrix=values[:,i].reshape(4,3)
            im=axis.imshow(matrix,aspect='auto',cmap='viridis',
                           norm=common or Normalize(0,matrix.max()))
            axis.set(xticks=range(3),xticklabels=R,yticks=range(4),yticklabels=VARS,
                     xlabel=r'Cells per $\lambda$',title=title)
            for (j,k), value in np.ndenumerate(matrix):
                rgb = im.cmap(im.norm(value))[:3]
                axis.text(k,j,f'{value:.{decimals}f}',ha='center',va='center',
                          color='black' if np.dot(rgb,[.2126,.7152,.0722])>.48 else 'white')
            if common is None:
                fig.colorbar(im,ax=axis,label=label)
        if common is not None:
            fig.colorbar(im,ax=ax,label=label)
        ax[0].set_ylabel(r'Variance of $\ln K$')
        save(fig,name)

    history=csv_rows('Training_History.csv')
    epochs=np.array([int(z['epoch']) for z in history])
    fig,ax=plt.subplots(3,1,figsize=(8,6.1),sharex=True,layout='constrained')
    styles=(
        (('train_loss','Training'),('validation_loss','Validation')),
        (('val_head_pct','Head'),('val_qx_pct',r'$q_x$'),('val_qy_pct',r'$q_y$')),
        (('val_boundary_mse','Boundary mismatch'),('val_cell_balance_mse','Cell water balance')))
    for axis,columns,ylabel in zip(ax,styles,('Weighted loss','Relative RMS error (%)','Mean squared mismatch')):
        for key,label in columns:
            y=np.array([float(z[key]) for z in history])
            if key.endswith('loss'):
                for j, mask in enumerate((epochs<=200, epochs>200)):
                    axis.semilogy(epochs[mask],y[mask],color={'train_loss':'#225b80','validation_loss':'#bc5800'}[key],
                                  label=label if j==0 else '')
            else:
                axis.semilogy(epochs,y,label=label)
        axis.axvline(200.5,color='.35',ls='--',lw=.8)
        axis.axvline(239,color='.35',ls=':',lw=.8)
        for marker in read('Training_Retrace_History.json'):
            axis.axvline(marker['after_epoch'],color='.7',lw=.55)
        axis.set_ylabel(ylabel);axis.grid(alpha=.22);axis.legend(frameon=False, loc='upper right')
    ax[-1].set_xlabel('Epoch')
    save(fig,'Fig03_Training_and_Validation')

    heatmaps(heat,'Fig04_Group_RMS','Relative RMS error (%)',3)
    samples=csv_rows('Original_Holdout_Metrics.csv')
    groups=[[z for z in samples if z['case']==c and not (c=='var_2_r4' and z['id']=='97')] for c in CASES]
    check(sum(map(len,groups))==1199,'Wrong Figure 5 display group')
    fig,ax=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    jitter=np.random.default_rng(42)
    x=np.arange(1,13)
    for k,(axis,title) in enumerate(zip(ax,TITLES)):
        ys=[vals(group,COLS)[:,k] for group in groups]
        axis.boxplot(ys,whis=(5,95),positions=x,widths=.55,showfliers=False,
                     medianprops={'color':'#bc5800'})
        for j,y in zip(x,ys):
            axis.scatter(j+jitter.uniform(-.22,.22,len(y)),y,s=6,color='#405064',alpha=.4,lw=0)
        axis.scatter(x,[rms(y) for y in ys],marker='D',color='#0072b2',edgecolor='white',linewidth=.45)
        axis.set(xticks=x,xticklabels=[f'{v}/{r}' for v in VARS for r in R],
                 xlabel=r'Variance of $\ln K$ / cells per $\lambda$',title=title)
        axis.tick_params(axis='x',rotation=40)
        axis.grid(axis='y',alpha=.2)
    ax[0].set_ylabel('Relative error (%)')
    save(fig,'Fig05_Original_Test_Distributions_Without_ID97')
    geometry=csv_rows('Geometry_Study.csv')
    base={(m['case'],m['target'],m['stage']):float(m['baseline_rms_pct']) for m in geometry if m['effect']=='ch1'}
    reduction=np.array([[100*(1-base[c,t,'saved_geometry_150']/base[c,t,'straight'])
                          for t in ('head','qx','qy')] for c in CASES])
    check(np.all(reduction>0),'Wrong Figure 11 geometry comparison')
    heatmaps(reduction,'Fig11_Geometry_Effect','Reduction (%)',1)

    fig,ax=plt.subplots(2,1,figsize=(7.1,5),sharex=True,
                        gridspec_kw={'height_ratios':(1.7,1)},layout='constrained')
    # t_ref = (x_control - x_release) / U and (x_control-x_release)/lambda = 96/5.
    tau=time*(96/5)
    for i,(name,color,ls) in enumerate((('FiPy','#222222','-'),('GalFNO','#0072b2','--'))):
        data=curves[:,i]; lo,hi=np.percentile(data,[5,95],axis=0)
        ax[0].fill_between(tau,lo,hi,color=color,alpha=.16,lw=0)
        ax[0].plot(tau,data.mean(axis=0),color=color,ls=ls,label=name)
    change=curves[:,1]-curves[:,0]
    lo,hi=np.percentile(change,[5,95],axis=0)
    ax[1].fill_between(tau,lo,hi,color='#0072b2',alpha=.2,lw=0)
    ax[1].axhline(0,color='#222222',lw=.8)
    ax[1].plot(tau,change.mean(axis=0),color='#0072b2')
    ax[0].set(ylabel='Cumulative arrival (%)',ylim=(0,102))
    ax[0].legend(frameon=False,loc='lower right')
    ax[1].set(xlim=(0,115.2),ylabel='GalFNO − FiPy (pp)',xlabel=r'$\tau=tU/\lambda$')
    for axis in ax: axis.grid(alpha=.22)
    save(fig,'Fig09_Experiment_A_Breakthrough')

    labels=[r'$Y$',r'$\partial_x Y$',r'$\partial_y Y$',r'$Y_{\mathrm{eff}}$',
            r'$T$',r'$\partial_x T$',r'$\partial_y T$',r'$S$']
    df=csv_rows('Figure12_Channel_Results.csv')
    fig, ax=plt.subplots(1,3,figsize=(10,3.2),sharey=True,layout='constrained')
    for axis,title,target in zip(ax,TITLES,('head','qx','qy')):
        shares=[float(z['importance_share_pct']) for z in df if z['target']==target]
        check(len(shares)==8 and np.isclose(sum(shares),100),'Wrong Figure 12 channel shares')
        axis.bar(range(8),shares,color=['#444444']*4+['#0072b2']*3+['#444444'])
        axis.set(xticks=range(8),xticklabels=labels,title=title,ylim=(0,102))
    ax[0].set_ylabel('Share of positive error increases (%)')
    save(fig,'Fig12_Input_Channel_Relevance')


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,help='Redraw archived numerical results into this folder')
    a=parser.parse_args()
    evidence=numerics()
    if a.output:
        make_plots(*evidence,a.output)
        subprocess.run([sys.executable,str(ROOT/'supplement/plot_s2.py'),
                        '--output',str(a.output/'FigS2_Full_Test_Errors.pdf')],check=True)
        print(f'Redrawn figures: {a.output}')


if __name__=='__main__':
    main()
