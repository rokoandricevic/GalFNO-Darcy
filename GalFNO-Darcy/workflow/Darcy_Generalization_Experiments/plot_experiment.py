#!/usr/bin/env python3
"""Compare field errors, paired pathlines and ensemble cumulative BTCs."""
import argparse,csv,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
import numpy as np
from experiments import (METRICS,EPOCH,RETRACES,array,digest,setup_case,read,exp_dir,data_root,TRAIN_DATA)
MODELS=("FiPy","GalFNO · two retraces")
COLORS=("#242424","#0072B2")
STYLES=("-","--")
N_PARTICLES,HORIZON=5000,20.

# Same native-face advection tracker as the transport sensitivity analysis.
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


def btcs_from_faces(get, n, seeds):
    t=np.linspace(0,HORIZON,2001)
    arrivals=[]
    for i in range(n):
        arrivals.append([arrivals_of(get(i,j,seeds)) for j in range(2)])
        if i==0 or (i+1)%10==0 or i+1==n:
            print(f"Particle tracking: {i+1}/{n} fields",flush=True)
    cdf=100/N_PARTICLES*np.array([[np.searchsorted(v,t,side="right") for v in pair]
                                    for pair in arrivals])
    pooled=[np.sort(np.concatenate([pair[j] for pair in arrivals])) for j in range(2)]
    events=np.unique(np.r_[0.,HORIZON,*pooled])
    count=n*N_PARTICLES
    gap=100*np.max(np.abs(np.searchsorted(pooled[1],events,side="right")-
                          np.searchsorted(pooled[0],events,side="right")))/count
    scores=[]
    for name,v,d in zip(MODELS,pooled,(0.,float(gap))):
        scores.append(dict(model=name,recovery_pct=100*len(v)/count,
                           t10_over_tref=quantile_injected(v,count,.1),
                           t50_over_tref=quantile_injected(v,count,.5),
                           t90_over_tref=quantile_injected(v,count,.9),
                           max_ensemble_btc_gap_vs_fipy_pp=d))
    return t,cdf,scores


def save(fig,out,name):
    for ext in ("pdf","png"):
        fig.savefig(out/f"{name}.{ext}",dpi=250)
    plt.close(fig)


def figure_btc(out,t,by_field,title,xmax):
    mu=by_field.mean(axis=0)
    low,high=np.percentile(by_field,[5,95],axis=0)
    paired=by_field[:,1]-by_field[:,0]
    gap=paired.mean(axis=0)
    pl,ph=np.percentile(paired,[5,95],axis=0)
    fig,ax=plt.subplots(3,1,figsize=(8.1,7.1),sharex=True,layout="constrained",
                       gridspec_kw={"height_ratios":[2,1,1.15]})
    for j,(m,c,ls) in enumerate(zip(MODELS,COLORS,STYLES)):
        ax[0].fill_between(t,low[j],high[j],color=c,alpha=.14,linewidth=0)
        ax[0].plot(t,mu[j],c=c,ls=ls,lw=1.9,label=f"{m} ({mu[j,-1]:.2f}% by cutoff)")
    ax[0].set(ylabel="Cumulative arrival (%)",ylim=(0,103),
              title="(a) Ensemble means and pointwise 5th–95th percentiles",xlim=(0,xmax))
    ax[0].legend(loc="lower right",fontsize=9)
    ax[1].plot(t,gap,c=COLORS[1],lw=1.5)
    ax[1].set(ylabel="Mean error (pp)",title="(b) Mean GalFNO − FiPy")
    ax[2].fill_between(t,pl,ph,color=COLORS[1],alpha=.19)
    ax[2].set(ylabel="Paired error (pp)",xlabel=r"Normalized time $t/t_{\rm ref}$",
              title="(c) Pointwise 5th–95th percentiles of per-field errors")
    for a in ax[1:]:
        a.axhline(0,c=COLORS[0],lw=.8)
    for a in ax:
        a.grid(alpha=.2)
    fig.suptitle(f"{title} · N = {len(by_field)}")
    save(fig,out,"01_Ensemble_BTC")
    with (out/"01_Ensemble_BTC.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(("time_over_tref","fipy_mean_pct","galfno_mean_pct","fipy_p05_pct",
                    "galfno_p05_pct","fipy_p95_pct","galfno_p95_pct",
                    "paired_mean_pp","paired_p05_pp","paired_p95_pp"))
        w.writerows(zip(t,*mu,*low,*high,gap,pl,ph))


def figure_errors(out,err,title):
    fig,axs=plt.subplots(1,3,figsize=(9.3,3.45),sharey=True,layout="constrained")
    for j,(label,ax) in enumerate(zip(("Head",r"Interior $q_x$",r"Interior $q_y$"),axs)):
        v=np.sort(err[:,j])
        rms=np.sqrt(np.mean(v*v))
        median,p95=np.percentile(v,[50,95])
        x=np.r_[0.,v,max(v[-1]*1.055,1e-6)]
        ax.step(x,np.r_[0.,100*np.arange(1,len(v)+1)/len(v),100.],where="post",lw=1.6,c=COLORS[1])
        ax.axvline(median,c="#555555",ls="--",lw=.85)
        ax.axvline(p95,c="#555555",ls=":",lw=.85)
        ax.text(.97,.06,f"RMS {rms:.2f}%\nMedian {median:.2f}%\n95th pct. {p95:.2f}%",
                transform=ax.transAxes,ha="right",va="bottom",fontsize=8,
                bbox=dict(facecolor="white",edgecolor="none",alpha=.92))
        ax.set(title=label,xlabel="Relative error (%)",xlim=(0,x[-1]),ylim=(0,103))
        ax.grid(alpha=.23)
    axs[0].set_ylabel("Realizations at or below error (%)")
    fig.suptitle(f"{title} · N = {len(err)}")
    save(fig,out,"02_Field_Error_Distributions")


def figure_examples(out,idx,ids,err,y,split,get,seeds,meta,release,collect,xmax):
    fig,ax=plt.subplots(2,3,figsize=(12.8,5.8),layout="constrained")
    lam=meta["lambda_integral_scale"]
    dx,dy=meta["dx"]/lam,meta["dy"]/lam
    shown=seeds[np.linspace(0,len(seeds)-1,24).round().astype(int)]
    for r,i in enumerate(idx):
        raw=y[split[i][1]]
        extent=(0,raw.shape[1]*dx,0,raw.shape[0]*dy)
        for j,(name,c,ls) in enumerate(zip(MODELS,COLORS,STYLES)):
            pane=ax[r,j]
            im=pane.imshow(raw,origin="lower",extent=extent,interpolation="nearest",cmap="viridis",aspect="equal")
            _,_,paths=get(i,j,shown,True)
            for path in paths:
                p=np.asarray(path)
                pane.plot(p[:,0]*dx,p[:,1]*dy,c="white",lw=.55,
                          path_effects=[patheffects.withStroke(linewidth=1.1,foreground="#26343c")])
            for f in (release,collect):
                pane.axvline(f*dx,c="#f7b482",ls="--",lw=1)
            kind=("near-median","largest")[r]
            pane.set(title=f"ID {ids[i]} · {name}",xlim=extent[:2],ylim=extent[2:],
                     xlabel=r"$x/\lambda$")
            if j==0:
                pane.set_ylabel(r"$y/\lambda$")
            arr=arrivals_of(get(i,j,seeds))
            ax[r,2].step(np.r_[0.,arr,HORIZON],np.r_[0.,np.arange(1,len(arr)+1),len(arr)]*100/N_PARTICLES,
                         where="post",c=c,ls=ls,label=name)
        fig.colorbar(im,ax=list(ax[r,:2]),label=r"$\ln K$",shrink=.78)
        btc=ax[r,2]
        btc.set(title=rf"{kind} $q_y$ error: {err[i,2]:.2f}%",xlim=(0,xmax),ylim=(0,103),
                ylabel="Cumulative arrival (%)",xlabel=r"Normalized time $t/t_{\rm ref}$")
        btc.legend(loc="lower right",fontsize=7)
        btc.grid(alpha=.2)
    fig.suptitle("Matched advective paths and breakthrough in two illustrative fields")
    save(fig,out,"03_Matched_Pathline_Examples")


def ensemble_stats(t,fields):
    m=fields.mean(axis=0); d=m[1]-m[0]
    return dict(mean_arrival_by_cutoff_pct=m[:,-1].tolist(),
                max_mean_btc_error_pp=float(np.max(abs(d))),
                time_grid_normalized_mae_pp=float(np.sum(.5*(abs(d[:-1])+abs(d[1:]))*np.diff(t))/(t[-1]-t[0])),
                paired_max_abs_error_p95_pp=float(np.percentile(np.max(abs(fields[:,1]-fields[:,0]),axis=-1),95)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment",choices=("A","B","C"),required=True)
    p.add_argument("--smoke-test",action="store_true")
    p.add_argument("--dataset",type=Path)
    p.add_argument("--training-data",type=Path,default=TRAIN_DATA)
    p.add_argument("--results",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--xmax",type=float,default=6.,help="Display range only. Tracking always stops at 20 t_ref.")
    p.add_argument("--reuse-btc",action="store_true",help="Reuse the verified BTC arrays in this figure folder; restyle without tracking again.")
    a=p.parse_args()
    if not 0<a.xmax<=HORIZON:p.error("--xmax must be in (0,20].")
    root=(a.dataset or (a.training_data if a.experiment=="C" else data_root(a.experiment,a.smoke_test))).resolve()
    results=(a.results or exp_dir(a.experiment,a.smoke_test)/"Predictions").resolve()
    out=(a.output or exp_dir(a.experiment,a.smoke_test)/"Figures").resolve()
    folder,m,split=setup_case(root,a.experiment,a.smoke_test)
    summary=read(results/"Final_Summary.json")
    n=len(split);ny,nx=m["grid_ny_nx"];dx,dy,u=(m[k] for k in ("dx","dy","U"))
    if (summary["experiment"]!=a.experiment or summary["smoke_test"]!=a.smoke_test
        or summary["n"]!=n or summary["grid_ny_nx"]!=[ny,nx] or summary["epoch"]!=EPOCH or
        summary["retraces"]!=RETRACES or summary["splits_sha256"]!=digest(root/"Splits.csv") or
        not np.allclose([summary[k] for k in ("dx","dy","U")],[dx,dy,u],rtol=1e-12,atol=0)):
        raise ValueError("Prediction metadata does not match the fixed experiment.")
    with (results/"Final_Metrics.csv").open(newline="") as f: rows=list(csv.DictReader(f))
    lookup={int(r["id"]):r for r in rows}; ids=np.array([z[0] for z in split])
    if len(rows)!=n or set(lookup)!=set(ids):raise ValueError("Missing or duplicated metric IDs.")
    ordered=[lookup[i] for i in ids]
    predrows=[int(r["prediction_row"]) for r in ordered]
    if set(predrows)!=set(range(n)) or any((int(r["source_row"]),int(r["gstools_seed"]))!=z[1:]
        or int(r["retraces"])!=2 for r,z in zip(ordered,split)):
        raise ValueError("Prediction rows do not match source rows/seeds.")
    err=np.asarray([[float(r[k]) for k in METRICS] for r in ordered])
    keep=np.array([bool(int(r["iqr_retained"])) for r in ordered])
    if not np.isfinite(err).all() or not np.allclose(np.sqrt(np.mean(err**2,axis=0)),summary["scores"]["rms_pct"]):
        raise ValueError("Metrics mismatch.")
    if ids[keep].tolist()!=summary["retained_ids"]:raise ValueError("IQR selection mismatch.")
    ref=[array(folder,k,m["n"],m) for k in ("Qx","Qy")]
    pred=[np.load(results/f"{k}_over_U.npy",mmap_mode="r",allow_pickle=False) for k in ("Qx","Qy")]
    if any(p.shape!=(n,*r.shape[1:]) or p.dtype!=np.float32 for p,r in zip(pred,ref)):
        raise ValueError("Prediction shape mismatch.")
    y=array(folder,"Y",m["n"],m)
    release,collect=nx//8,7*nx//8
    seeds=ny/4+(np.arange(N_PARTICLES)+.5)*(ny/2)/N_PARTICLES
    tref=(collect-release)*dx/u # unit porosity, identical to original transport comparison
    def get(i,j,z,paths=False):
        faces=tuple(q[split[i][1]]/u for q in ref) if j==0 else tuple(q[predrows[i]] for q in pred)
        return track(*faces,dx,dy,release,collect,z,HORIZON,10000*(nx//128),save_paths=paths)
    # Do not silently reuse results from another realization batch or checkpoint.
    cache=out/"BTC_Field_Curves_all.npz"; info=out/"Figure_Summary.json"
    signature=dict(experiment=a.experiment,checkpoint_sha256=summary["checkpoint_sha256"],
        metrics_sha256=digest(results/"Final_Metrics.csv"),splits_sha256=summary["splits_sha256"],
        n=n,grid_ny_nx=[ny,nx],particles_per_field=N_PARTICLES,release_face_column=release,
        collection_face_column=collect,release_y_cell_widths=[ny/4,3*ny/4],t_ref=tref,horizon=HORIZON)
    if a.reuse_btc:
        s=read(info)
        if s["signature"]!=signature:raise ValueError("Cached BTCs do not match this run.")
        with np.load(cache,allow_pickle=False) as z:
            if not np.array_equal(z["ids"],ids) or not np.array_equal(z["iqr_retained"],keep):
                raise ValueError("Cached BTC selection mismatch.")
            t,curves=z["time_over_tref"],z["cumulative_arrival_pct"]
        if curves.shape!=(n,2,2001) or not np.array_equal(t,np.linspace(0,HORIZON,2001)):
            raise ValueError("Cached curve grid mismatch.")
        print("Using existing verified BTCs.",flush=True)
    else:
        out.mkdir(parents=True,exist_ok=False)
        t,curves,_=btcs_from_faces(get,n,seeds)
        np.savez_compressed(cache,ids=ids,iqr_retained=keep,time_over_tref=t,cumulative_arrival_pct=curves)
    if not np.isfinite(curves).all() or np.any(curves<0) or np.any(curves>100+1e-8) or np.any(np.diff(curves,axis=-1)<-1e-8):
        raise ValueError("Invalid BTC values.")
    label=f"{a.experiment}: variance {m['variance']:g}, {m['cells_per_lambda']} cells per λ, {ny} × {nx} grid"
    stats={}
    for cohort,mask in (("All",np.ones(n,bool)),("IQR_Retained",keep)):
        if not mask.any():continue
        dest=out/cohort;dest.mkdir(exist_ok=True)
        title=label+(" · all fields" if cohort=="All" else " · IQR-retained fields")
        figure_btc(dest,t,curves[mask],title,a.xmax)
        figure_errors(dest,err[mask],title)
        stats[cohort]=ensemble_stats(t,curves[mask])
    low=int(np.argmin(abs(err[:,2]-np.median(err[:,2])))); high=int(np.argmax(err[:,2]))
    figure_examples(out,[low,high],ids,err,y,split,get,seeds,m,release,collect,a.xmax)
    info.write_text(json.dumps(dict(signature=signature,cohort_metrics=stats,display_xmax=a.xmax,
        examples=dict(near_median_qy_id=int(ids[low]),largest_qy_id=int(ids[high]))),indent=2,allow_nan=False)+"\n")
    print(f"Saved figures for {label}: {out}",flush=True)
if __name__=="__main__":main()
