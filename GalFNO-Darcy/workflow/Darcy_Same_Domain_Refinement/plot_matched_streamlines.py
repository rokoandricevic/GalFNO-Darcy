#!/usr/bin/env python3
"""Compare streamlines for the same release points on both grids using saved fluxes."""
import argparse
from pathlib import Path

import darcy_preparation as prep
from experiments import read,digest,setup_case
from run_refinement import DEFAULT_C,DEFAULT_RUN,TRAIN_DATA,matching_c,write_csv,verify_fine
from compare_refinement import index_metrics,metrics_for
from plot_experiment import track,plt,save,COLORS,STYLES,HORIZON
from matplotlib.lines import Line2D
import numpy as np

STATIONS=np.array([10.,16.,22.,28.])

def y_at(path,x):
    hit=np.flatnonzero((path[:-1,0]<x)&(path[1:,0]>=x))
    if not len(hit):
        return np.nan
    a,b=path[hit[0]],path[hit[0]+1]
    return a[1]+(x-a[0])*(b[1]-a[1])/(b[0]-a[0])

def data(source,meta,results,n):
    ref=[prep.open_array(source,k,meta) for k in ("Qx","Qy","Y")]
    pre=[np.load(results/f"{k}_over_U.npy",mmap_mode="r",allow_pickle=False) for k in ("Qx","Qy")]
    if any(p.shape!=(n,*q.shape[1:]) or p.dtype!=np.float32 for p,q in zip(pre,ref)):
        raise ValueError(f"Unexpected discharge arrays in {results}.")
    return meta,ref,pre

def trace(dataset,row,pred_row,nseed):
    m,ref,pre=dataset
    ny,nx=m["grid_ny_nx"]
    dx,dy,lam=(m[k] for k in ("dx","dy","lambda_integral_scale"))
    release=ny/4+(np.arange(nseed)+.5)*ny/(2*nseed)
    cases=((ref[0][row]/m["U"],ref[1][row]/m["U"]),(pre[0][pred_row],pre[1][pred_row]))
    paths=[]
    for qx,qy in cases:
        _,_,p=track(qx,qy,dx,dy,nx//8,7*nx//8,release,HORIZON,10000*nx//128,save_paths=True)
        paths.append([np.asarray(a)*np.array([dx,dy])/lam for a in p])
    return paths, ref[2][row]

def plot_examples(out, examples, nseed):
    plt.rcParams.update({"pdf.fonttype":42})
    legend=[Line2D([0],[0],color=c,ls=s,label=m) for c,s,m in zip(COLORS,STYLES,("FiPy","GalFNO"))]
    ids=list(examples)
    fig,axes=plt.subplots(len(ids),2,figsize=(9.6,2.65*len(ids)),
                         sharex=True,sharey=True,squeeze=False,layout="constrained")
    show=np.unique(np.linspace(0,nseed-1,19,dtype=int))
    for i,(id_,runs) in enumerate(examples.items()):
        lo,hi=min(float(y.min()) for _,y in runs),max(float(y.max()) for _,y in runs)
        for ax,(paths,y),r in zip(axes[i],runs,(4,8)):
            im=ax.imshow(y,extent=(0,32,0,16),origin="lower",cmap="Greys",alpha=.33,vmin=lo,vmax=hi)
            for set_,c,s in zip(paths,COLORS,STYLES):
                for j in show:
                    p=set_[j]
                    ax.plot(p[:,0],p[:,1],color=c,ls=s,lw=.82)
            ax.set_title(f"Held-out ID {id_} · r = {r}",fontsize=10)
            ax.set(xlim=(0,32),ylim=(0,16),aspect="equal")
            for x in (4,28):
                ax.axvline(x,color=".45",ls=":",lw=.7)
        fig.colorbar(im,ax=list(axes[i]),shrink=.79,label=r"$\ln K$")
        axes[i,0].set_ylabel(r"$y/\lambda$")
    for ax in axes[-1]:
        ax.set_xlabel(r"$x/\lambda$")
    axes[0,0].legend(handles=legend,loc="upper right",fontsize=8)
    save(fig,out,"Refinement_Matched_Streamlines")

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot",type=Path,help="Completed Pilot_20 or Variance1_Pilot_20 directory.")
    p.add_argument("--training-data",type=Path,default=TRAIN_DATA)
    p.add_argument("--control",type=Path,default=DEFAULT_C)
    p.add_argument("--run",type=Path,default=DEFAULT_RUN)
    p.add_argument("--seeds",type=int,default=121)
    a=p.parse_args(argv)
    if a.seeds<2:
        p.error("At least two matched release points are required.")
    out=a.pilot.resolve()
    manifest=read(out/"Manifest.json")
    selected=[tuple(x[1:]) for x in manifest["pairs"]]
    fine=read(out/"Data"/"Dataset_Metadata.json")
    verify_fine(out/"Data",fine,manifest)
    if manifest.get("variance")==1:
        c_folder,c_meta,_=setup_case(a.training_data,"C1")
        control=out/"Coarse_Control"
        s=read(control/"Predictions"/"Subset_Summary.json")
        if s["manifest_sha256"]!=digest(out/"Manifest.json") or s["checkpoint_sha256"]!=manifest["checkpoint_sha256"]:
            raise ValueError("Coarse control does not match the pilot.")
        c_metric=index_metrics(control/"Predictions"/"Stage_Metrics.csv")
    else:
        control=a.control
        c_folder,c_meta,_,ck,split,c_metric=matching_c(a.training_data,control,a.run)
        if (ck,split)!=(manifest["checkpoint_sha256"],manifest["coarse_splits_sha256"]):
            raise ValueError("The archived coarse run differs from the one used in this pilot.")
    s=read(out/"Predictions"/"Final_Summary.json")
    if s["manifest_sha256"]!=digest(out/"Manifest.json") or s["checkpoint_sha256"]!=manifest["checkpoint_sha256"]:
        raise ValueError("Fine predictions do not match the pilot.")
    metrics_for(selected,index_metrics(out/"Predictions"/"Stage_Metrics.csv"),c_metric,fine["case"])
    src=[data(c_folder,c_meta,control/"Predictions",sum(k==2 for _,k in c_metric)),
         data(out/"Data",fine,out/"Predictions",len(selected))]
    entries=[]
    examples={}
    for i,(id_,coarse_row,_) in enumerate(selected):
        c_row=int(c_metric[id_,2]["prediction_row"])
        for d,r,u,v in zip(src,(4,8),(coarse_row,i),(c_row,i)):
            paths,y=trace(d,u,v,a.seeds)
            if i<3:
                examples.setdefault(id_,[]).append((paths,y))
            for x in STATIONS:
                yf,yg=[np.array([y_at(p,x) for p in section]) for section in paths]
                pair=np.isfinite(yf)&np.isfinite(yg)
                delta=yg[pair]-yf[pair]
                entries.append((id_,r,x,a.seeds,int(np.isfinite(yf).sum()),int(np.isfinite(yg).sum()),
                                int(pair.sum()),float(np.sqrt(np.mean(delta**2))) if delta.size else None))
    write_csv(out/"Paired_Streamline_Misfit.csv",
              ("test_id","cells_per_lambda","x_over_lambda","n_released","n_fipy","n_galfno",
               "n_both","rms_transverse_displacement_error_over_lambda"),entries)
    s=[]
    for r in (4,8):
        for x in STATIONS:
            part=[e for e in entries if e[1:3]==(r,x)]
            v=[e[-1] for e in part if e[-1] is not None]
            s.append(dict(r=r,x_over_lambda=x,n_fields=len(part),n_fields_with_matches=len(v),
                          median_field_rms_error_over_lambda=float(np.median(v)) if v else None,
                          matched_fraction=sum(e[6] for e in part)/sum(e[3] for e in part)))
    prep.write_json(out/"Streamline_Summary.json",s)
    plot_examples(out,examples,a.seeds)
    print(f"Matched streamline figure and statistics: {out}")

if __name__=="__main__":
    main()
