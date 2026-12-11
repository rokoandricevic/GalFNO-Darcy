"""Compare paired native-grid errors and common-domain breakthrough curves."""
import numpy as np

import darcy_preparation as prep
from experiments import EPOCH, RETRACES, METRICS, read, digest

def index_metrics(path):
    from run_refinement import read_csv
    p=read_csv(path)
    q={(int(r["id"]),int(r["retraces"])):r for r in p}
    if len(q)!=len(p):
        raise ValueError(f"Duplicate stage record in {path}")
    return q

def metrics_for(selected, d_metrics, c_metrics, fine_case="var_2_r8"):
    expected={(id_,k) for id_,_,_ in selected for k in range(3)}
    if set(d_metrics)!=expected:
        raise ValueError("Fine metrics do not match the planned cohort and stages.")
    err=np.empty((3,len(selected),2,len(METRICS)))
    for i,(id_,_,seed) in enumerate(selected):
        for k in range(3):
            d=d_metrics[id_,k]
            if d["case"]!=fine_case or (int(d["source_row"]),int(d["gstools_seed"]),
                                     int(d["prediction_row"]))!=(i,seed,i):
                raise ValueError(f"Fine metric row does not match realization {id_}.")
            err[k,i,0]=[float(c_metrics[id_,k][v]) for v in METRICS]
            err[k,i,1]=[float(d[v]) for v in METRICS]
    if not np.isfinite(err).all() or np.any(err<0):
        raise ValueError("Invalid native-grid relative errors.")
    return err

def collect_btc(folder, meta, output, source_rows, pred_rows, n_preds):
    from plot_experiment import track, btcs_from_faces, N_PARTICLES, HORIZON
    n=len(source_rows)
    ny,nx=meta["grid_ny_nx"]
    dx,dy,u=(meta[k] for k in ("dx","dy","U"))
    ref=[prep.open_array(folder,k,meta) for k in ("Qx","Qy")]
    p=[np.load(output/f"{k}_over_U.npy",mmap_mode="r",allow_pickle=False) for k in ("Qx","Qy")]
    if any(z.shape!=(n_preds,*r.shape[1:]) or z.dtype!=np.float32 for z,r in zip(p,ref)):
        raise ValueError(f"Unexpected predicted discharge shape or dtype in {output}.")
    release,collection=nx//8,7*nx//8
    seeds=ny/4+(np.arange(N_PARTICLES)+.5)*(ny/2)/N_PARTICLES
    def get(i,j,z):
        faces=[a[source_rows[i]]/u for a in ref] if j==0 else [a[pred_rows[i]] for a in p]
        return track(*faces,dx,dy,release,collection,z,HORIZON,10000*(nx//128))
    return btcs_from_faces(get,n,seeds)[:2]

def coarse_btc(control, folder, meta, selected, metrics, manifest):
    from plot_experiment import N_PARTICLES, HORIZON
    old=control/"Figures"
    archive=old/"BTC_Field_Curves_all.npz"
    if archive.is_file() and (old/"Figure_Summary.json").is_file():
        s=read(old/"Figure_Summary.json")["signature"]
        expected=dict(experiment="C",checkpoint_sha256=manifest["checkpoint_sha256"],
            metrics_sha256=digest(control/"Predictions"/"Final_Metrics.csv"),
            splits_sha256=manifest["coarse_splits_sha256"],n=100,grid_ny_nx=[64,128],
            particles_per_field=N_PARTICLES, release_face_column=16,collection_face_column=112,
            release_y_cell_widths=[16.0,48.0],t_ref=.75*meta["domain"][0]/meta["U"],horizon=HORIZON)
        if any(s.get(k)!=v for k,v in expected.items()):
            raise ValueError("The archived C BTC cache does not match the verified C predictions. "
                             "Move the stale cache aside or point --control to the correct directory.")
        with np.load(archive,allow_pickle=False) as z:
            ids=list(map(int,z["ids"]))
            arr=z["cumulative_arrival_pct"]
            t=z["time_over_tref"]
        if (ids!=sorted(i for i,k in metrics if k==2) or arr.shape!=(100,2,2001)
            or not np.array_equal(t,np.linspace(0,HORIZON,2001))):
            raise ValueError("Invalid C BTC grid, shape or realization IDs.")
        print("Reusing archived C breakthrough curves for the paired IDs.",flush=True)
        return t,arr[[ids.index(i) for i,_,_ in selected]]
    print("Coarse BTC cache absent: tracking the saved coarse discharges.",flush=True)
    return collect_btc(folder,meta,control/"Predictions",[r for _,r,_ in selected],
                       [int(metrics[i,2]["prediction_row"]) for i,_,_ in selected],
                       sum(k==2 for _,k in metrics))

def plot_btc(out,tau,c,d):
    from plot_experiment import plt,save,COLORS,STYLES
    plt.rcParams.update({"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    f,axes=plt.subplots(2,2,figsize=(8.7,4.6),sharex=True,sharey="row",
                       layout="constrained",gridspec_kw={"height_ratios":[1.6,1]})
    for j,(x,title) in enumerate(zip((c,d),("Original grid · r = 4","Refined grid · r = 8"))):
        a,b=axes[:,j]
        lo,hi=np.percentile(x,[5,95],axis=0)
        for k,label in enumerate(("FiPy","GalFNO")):
            a.fill_between(tau,lo[k],hi[k],color=COLORS[k],alpha=.16)
            a.plot(tau,x[:,k].mean(0),STYLES[k],color=COLORS[k],label=label)
        paired=x[:,1]-x[:,0]
        lo,hi=np.percentile(paired,[5,95],axis=0)
        b.fill_between(tau,lo,hi,color=COLORS[1],alpha=.18)
        b.axhline(0,color=".25",lw=.7)
        b.plot(tau,paired.mean(0),color=COLORS[1])
        a.set(title=title,ylim=(0,103))
        b.set(xlabel=r"Dimensionless time $\tau=tU/\lambda$",xlim=(0,144))
        a.grid(alpha=.2)
        b.grid(alpha=.2)
    axes[0,0].set_ylabel("Cumulative arrival (%)")
    axes[1,0].set_ylabel("GalFNO − FiPy (pp)")
    axes[0,0].legend(loc="lower right",frameon=False)
    save(f,out,"Refinement_Breakthrough")

def compare(out,folder,fine,selected,control,c_folder,coarse,c_metrics,manifest,no_btc):
    from run_refinement import write_csv
    p=out/"Predictions"
    d_summary=read(p/"Final_Summary.json")
    expected=dict(experiment="D",n=len(selected),case=fine["case"],epoch=EPOCH,retraces=RETRACES,
                  checkpoint_sha256=manifest["checkpoint_sha256"],
                  manifest_sha256=digest(out/"Manifest.json"),
                  grid_ny_nx=fine["grid_ny_nx"],dx=fine["dx"],dy=fine["dy"],U=fine["U"])
    if any(d_summary.get(k)!=v for k,v in expected.items()):
        raise ValueError("Fine prediction metadata does not match the planned experiment.")
    d_metrics=index_metrics(p/"Stage_Metrics.csv")
    err=metrics_for(selected,d_metrics,c_metrics,fine["case"])
    columns=("test_C_id","gstools_seed","retraces","variable","coarse_error_pct","fine_error_pct",
             "fine_minus_coarse_pp")
    write_csv(out/"Paired_Field_Errors.csv",columns,(
        (id_,seed,k,v,*err[k,i,:,j],err[k,i,1,j]-err[k,i,0,j])
        for i,(id_,_,seed) in enumerate(selected) for k in range(3) for j,v in enumerate(METRICS)))
    stages=[]
    for k,s in enumerate(err):
        rms=np.sqrt(np.mean(s**2,axis=0))
        stages.append(dict(retraces=k,coarse_rms_pct=rms[0].tolist(),fine_rms_pct=rms[1].tolist(),
                           median_paired_fine_minus_coarse_pp=np.median(s[:,1]-s[:,0],axis=0).tolist()))
    result=dict(n=len(selected),smoke_test=manifest["smoke_test"],metric_order=METRICS,
                all_pairs_included=True,stages=stages)
    last=stages[-1]
    print(f"Two-retrace RMS head, qx, qy (%): C subset {last['coarse_rms_pct']}; fine {last['fine_rms_pct']}",flush=True)
    if not no_btc:
        from plot_experiment import ensemble_stats, HORIZON
        dnpz=out/"Paired_BTC.npz"
        factor=.75*coarse["domain"][0]/coarse["lambda_integral_scale"]
        sig=dict(plan_sha256=digest(out/"Manifest.json"),fine_metrics_sha256=digest(p/"Stage_Metrics.csv"),
                 coarse_metrics_sha256=digest(control/"Predictions"/"Stage_Metrics.csv"))
        ids=[i for i,_,_ in selected]
        if dnpz.is_file() and (out/"BTC_Provenance.json").is_file():
            if read(out/"BTC_Provenance.json")!=sig:
                raise ValueError("BTC output no longer matches these predictions or the paired cohort.")
            with np.load(dnpz,allow_pickle=False) as z:
                if not np.array_equal(z["test_C_ids"],ids):
                    raise ValueError("BTC IDs do not match this cohort.")
                t,c,d=z["time_over_tref"],z["coarse_curves_pct"],z["fine_curves_pct"]
            print("Reusing verified paired breakthrough curves.",flush=True)
        else:
            t,c=coarse_btc(control,c_folder,coarse,selected,c_metrics,manifest)
            print("Tracking fine-grid discharges.",flush=True)
            fine_t,d=collect_btc(folder,fine,p,range(len(ids)),range(len(ids)),len(ids))
            if not np.array_equal(t,fine_t):
                raise ValueError("Coarse and fine BTC time grids differ.")
            np.savez_compressed(dnpz,test_C_ids=ids,time_over_tref=t,tau=factor*t,
                                coarse_curves_pct=c,fine_curves_pct=d)
            prep.write_json(out/"BTC_Provenance.json",sig)
        if not np.array_equal(t,np.linspace(0,HORIZON,2001)) or any(
            x.shape!=(len(ids),2,t.size) or not np.isfinite(x).all() or np.any(x<0) or
            np.any(x>100+1e-8) or np.any(np.diff(x,axis=-1)<-1e-8) for x in (c,d)):
            raise ValueError("Invalid archived or computed BTC curves.")
        a,b=c.mean(0),d.mean(0)
        result["breakthrough"]=dict(particles_per_field=5000, tau_per_tref=factor,
              coarse=ensemble_stats(t,c),fine=ensemble_stats(t,d),
              max_mean_fipy_grid_change_pp=float(np.max(abs(b[0]-a[0]))))
        plot_btc(out,factor*t,c,d)
    prep.write_json(out/"Refinement_Summary.json",result)
