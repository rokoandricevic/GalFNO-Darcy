#!/usr/bin/env python3
"""Eight-channel importance of the frozen 12-group GalFNO Darcy model.

Requires the run's trainer snapshot and original Manuscript_Data.
Uses no training updates. --study geometry / retraces are fixed-model comparisons,
not historical training-epoch attribution. Run --plot-only to restyle results.

The eight importance shares sum to 100% of positive increases in the mean
squared per-field relative error for a particular target, group, and stage.
They are descriptive, nonadditive sensitivities. The companion signed
RMS and median paired changes retain effects that improve accuracy when
perturbed. Individual channels are derived from the same conductivity field;
masking or shuffling one does not produce a physically independent input.
Joint blocks are intentionally reported separately, not in the 100% shares.

All summaries include the unfiltered held-out fields; an extra IQR summary
uses the original checkpoint's fixed selection. The saved checkpoint mean
is used even in straight inputs; for a spatially constant straight-row
channel, mean masking can change its offset. Whole-field permutation is a
complementary test of information varying across fields in that case.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import hashlib
import importlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

CASES = tuple(f"var_{v}_r{r}" for v in ("0p25","1","2","3") for r in (2,4,8))
NAMES = ("Y","dY/dx","dY/dy","Yeff","T","dT/dx","dT/dy","S")
LABELS = (r"$Y$",r"$\partial_xY$",r"$\partial_yY$",r"$Y_{\mathrm{eff}}$",
          r"$T$",r"$\partial_xT$",r"$\partial_yT$",r"$S$")
TARGETS = ("head","qx","qy","combined_flux")
TARGET_LABELS = ("Head",r"Interior $q_x$",r"Interior $q_y$","Combined interior flux")
BLOCKS = {"streamtube_block": (4,5,6), "fixed_block": (0,1,2,3,7)}
EFFECTS = {**{f"ch{i+1}":(i,) for i in range(8)},**BLOCKS}
SINGLES = tuple(f"ch{i+1}" for i in range(8))
METHODS = ("mean","permute")
FIGURE_STYLE = {
    "dpi": 240,
    "cmap_contribution": "viridis",
    "cmap_delta": "RdBu_r",
    "fixed_color": "#586a7e",
    "streamtube_color": "#D55E00",
    "contribution_title": "Relative channel importance",
    "delta_title": "Median paired change in relative prediction error",
}
plt.rcParams.update({"pdf.fonttype":42, "font.size":10,
                     "axes.spines.top":False, "axes.spines.right":False})


def json_read(p):
    return json.loads(p.read_text())


def read_csv(p):
    with p.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(p, columns, rows):
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(columns); w.writerows(rows)


def digest(p):
    with p.open("rb") as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
        return h.hexdigest()


def chunks(n,batch):
    return (slice(i,min(i+batch,n)) for i in range(0,n,batch))


def group_label(c):
    return c.split("_")[1].replace("p",".")+" / "+c.split("_r")[-1]


def save(fig,out,name):
    for ext in ("pdf","png"):
        fig.savefig(out/f"{name}.{ext}",dpi=FIGURE_STYLE["dpi"],bbox_inches="tight")
    plt.close(fig)


def errors(pred,target):
    """Per-field relative L2 error %, excluding the boundary flux faces."""
    numer,denom=[],[]
    for k,(p,r) in enumerate(zip(pred,target)):
        if k==1:
            p,r=p[:,:,1:-1],r[:,:,1:-1]
        elif k==2:
            p,r=p[:,1:-1,:],r[:,1:-1,:]
        p,r=np.asarray(p,dtype=np.float64),np.asarray(r,dtype=np.float64)
        # Keep raw sums to form a joint vector flux error, not an average of
        # the two component-wise percentages.
        numer.append(np.square(p-r).sum(axis=(1,2)))
        denom.append(np.square(r).sum(axis=(1,2)))
    n=np.column_stack([*numer,numer[1]+numer[2]])
    d=np.column_stack([*denom,denom[1]+denom[2]])
    result=100*np.sqrt(n/np.maximum(d,1e-24))
    if not np.isfinite(result).all():
        raise ValueError("Non-finite field error.")
    return result


def perturb(x, channel_ids, mu, donor=None):
    out=x.copy()
    c=list(channel_ids)
    if donor is None:
        # The network itself standardizes raw inputs; this is exactly zero
        # in its normalized input space, not raw physical zero.
        out[:,c,:,:]=mu[c][None,:,None,None]
    else:
        out[:,c,:,:]=x[donor][:,c,:,:]
    return out


def donor_maps(n,repeats,seed):
    if n<2:
        raise ValueError("Permutation requires at least two selected fields per group.")
    rng=np.random.default_rng(seed)
    result=[]
    for _ in range(repeats):
        order=rng.permutation(n)
        donor=np.empty(n,dtype=int)
        donor[order]=np.roll(order,int(rng.integers(1,n)))
        result.append(donor)
    return result


class FrozenModel:
    def __init__(self,a):
        import torch
        self.torch=torch
        torch.set_num_threads(a.threads)
        trainer_dir=a.run.resolve()
        if not (trainer_dir/"train_darcy_manuscript.py").is_file():
            trainer_dir=trainer_dir.parent.parent
        if not (trainer_dir/"train_darcy_manuscript.py").is_file():
            raise FileNotFoundError("Missing train_darcy_manuscript.py in run or trainer folder.")
        sys.path.insert(0,str(trainer_dir))
        trainer=importlib.import_module("train_darcy_manuscript")
        if tuple(trainer.NAMES)!=NAMES:
            raise ValueError("The trainer's eight input channels are not those supported here.")
        self.trainer=trainer
        self.data=trainer.Fields(a.dataset)
        if set(self.data.cases)!=set(CASES):
            raise ValueError("Expected the original 12-group dataset.")
        split=a.dataset/"Splits.csv"
        archived=a.run/"Dataset_Splits.csv"
        if archived.is_file() and digest(split)!=digest(archived):
            raise ValueError("Dataset split differs from the training run.")
        config=a.run/"Run_Config.json"
        if config.is_file():
            saved=json_read(config).get("split_sha256")
            if saved and saved!=digest(split):
                raise ValueError("Dataset split hash does not match Run_Config.json.")
        self.summary=json_read(a.run/"Summary.json")
        ck=torch.load(a.run/"Model_best.pth",map_location="cpu",weights_only=True)
        if any(ck[k]!=self.summary[k] for k in ("epoch","geometry_epoch")):
            raise ValueError("Summary and selected checkpoint differ.")
        self.epoch,self.geometry=int(ck["epoch"]),int(ck["geometry_epoch"])
        self.device=torch.device(a.device)
        self.net=trainer.GalFNO().to(self.device)
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.mu=self.net.mu.detach().cpu().numpy().reshape(8).copy()
        self.sd=self.net.sd.detach().cpu().numpy().reshape(8).copy()
        if not (np.isfinite(self.mu).all() and np.isfinite(self.sd).all() and np.all(self.sd>0)):
            raise ValueError("Invalid saved normalization.")
        if self.geometry:
            self.data.set_geometry(a.run,self.geometry)
        self.batch=a.batch
        self.saved_label=f"saved_geometry_{self.geometry:03d}"
        rows=read_csv(a.run/"Test_Metrics.csv")
        self.recorded={(r["case"],int(r["id"])):np.array(
                     [float(r[k]) for k in ("head_pct","qx_interior_pct","qy_interior_pct")])
                     for r in rows}
        expected={(c,int(i)+1) for c,(s,_,_) in self.data.cases.items() for i in s["test"]}
        if len(self.recorded)!=len(rows) or self.recorded.keys()!=expected:
            raise ValueError("Saved test metrics do not match the archived test split.")
        for c,(s,_,_) in self.data.cases.items():
            v=np.stack([self.recorded[c,int(i)+1] for i in s["test"]])
            if not np.allclose(np.sqrt(np.mean(v*v,axis=0)),self.summary["test_group_rms"][c],
                               rtol=1e-5,atol=1e-7):
                raise ValueError(f"Test metrics differ from Summary.json for {c}.")

    def predict(self,x,refs,need_flux=False):
        err=[]
        qx,qy=[],[]
        with self.torch.inference_mode():
            for sl in chunks(len(x),self.batch):
                raw=self.torch.from_numpy(np.ascontiguousarray(x[sl])).to(self.device)
                values=tuple(p.cpu().numpy() for p in self.net(raw))
                if not all(np.isfinite(p).all() for p in values):
                    raise ValueError("Non-finite prediction under input perturbation.")
                err.append(errors(values,tuple(r[sl] for r in refs)))
                if need_flux:
                    qx.append(values[1]); qy.append(values[2])
        return np.concatenate(err),(np.concatenate(qx),np.concatenate(qy)) if need_flux else None

    def retrace(self,x,flux,dx,dy,pool):
        jobs=((dx,dy,y,qx,qy) for y,qx,qy in zip(x[:,0],*flux))
        f=self.trainer.trace_job
        result=list(pool.map(f,jobs,chunksize=1) if pool else map(f,jobs))
        g=np.stack([v[0] for v in result])
        fractions=np.asarray([v[1] for v in result])
        if (g.shape!=(len(x),3,*x.shape[-2:]) or not np.isfinite(g).all()
                or not np.isfinite(fractions).all() or np.any((fractions<0)|(fractions>1))):
            raise ValueError("Invalid regenerated streamtube channels.")
        updated=x.copy()
        updated[:,4:7]=g
        return updated,fractions

    def group(self,c,selected):
        _,arrays,(_,_,u)=self.data.cases[c]
        x=np.array(arrays["Inputs"][selected],dtype=np.float32,copy=True)
        refs=(arrays["Head"][selected],arrays["Qx"][selected]/u,arrays["Qy"][selected]/u)
        final=np.array(self.data.raw(c,selected),dtype=np.float32,copy=True)
        if not (np.isfinite(x).all() and np.isfinite(final).all()):
            raise ValueError(f"Invalid input in {c}.")
        return x,final,refs

    def retained_flags(self,c,selected):
        # Screen on the original, unperturbed checkpoint scores for the whole
        # group, even when the diagnostic uses a smaller random subsample.
        ids=self.data.cases[c][0]["test"]
        flux=np.stack([self.recorded[c,int(i)+1][1:] for i in ids])
        q1,q3=np.percentile(flux,[25,75],axis=0)
        lo,hi=q1-1.5*(q3-q1),q3+1.5*(q3-q1)
        val=np.stack([self.recorded[c,int(i)+1][1:] for i in selected])
        return np.all((val>=lo)&(val<=hi),axis=1)


def stage_inputs(model,a,c,selected,x,final,refs,pool):
    """Yield matching input stages at the same fixed model and normalization."""
    if a.study in ("final","geometry","retraces"):
        yield model.saved_label,final,None,None
    if a.study=="final":
        return
    dx,dy,_=model.data.cases[c][2]
    if a.study=="geometry":
        yield "straight",x,None,None
        # Additional archived geometries only if all 12 groups are present.
        for e in a.extra_geometries:
            path=a.run/f"Geometry_{e:03d}"/f"{c}.npy"
            g=np.load(path,mmap_mode="r",allow_pickle=False)
            if g.shape!=(len(model.data.cases[c][1]["Inputs"]),3,*x.shape[-2:]):
                raise ValueError(f"Geometry shape differs: {path}")
            alt=x.copy(); alt[:,4:7]=g[selected]
            yield f"saved_geometry_{e:03d}",alt,None,None
    if a.study=="retraces":
        clean=x
        frac=None
        for k in range(a.retraces+1):
            base,flux=model.predict(clean,refs,need_flux=k<a.retraces)
            yield "straight" if k==0 else f"fresh_retrace_{k}",clean,base,frac
            if k<a.retraces:
                clean,frac=model.retrace(clean,flux,dx,dy,pool)


def rms(arr,axis=0):
    return np.sqrt(np.mean(np.square(arr),axis=axis))


def summarize(base,ablated):
    """ablated: (repeat, effect, realization, target)."""
    b2=np.mean(base**2,axis=0)
    a2=np.mean(ablated**2,axis=(0,2))
    delta2=a2-b2[None,:]
    relative_gain=np.divide(delta2,b2[None,:],out=np.full_like(delta2,np.nan),
                            where=b2[None,:]>1e-24)*100
    pos=np.maximum(delta2[:8],0)
    scale=pos.sum(axis=0)
    shares=np.divide(pos,scale[None,:],out=np.full_like(pos,np.nan),
                     where=scale[None,:]>1e-24)*100
    # The earlier Darcy figure shows the median within-field change (pp).
    paired=ablated.mean(axis=0)-base[None,:,:]
    return (np.sqrt(b2),np.sqrt(a2),delta2,relative_gain,shares,
            np.median(paired,axis=1),np.percentile(paired,[5,95],axis=1))


SUMMARY_COLS=("stage","cohort","case","n_fields","target","effect","channels",
              "baseline_rms_pct","perturbed_rms_pct","rms_change_pp","mean_squared_error_change_pct2",
              "relative_squared_error_increase_pct","importance_share_pct","median_paired_change_pp",
              "paired_p05_pp","paired_p95_pp")


def summarize_rows(stage,cohort,case,base,pert):
    base_rms,other,delta,rel,share,med,band=summarize(base,pert)
    for ei,(effect,ch) in enumerate(EFFECTS.items()):
        for k,target in enumerate(TARGETS):
            yield (stage,cohort,case,len(base),target,effect,";".join(NAMES[j] for j in ch),
                   base_rms[k],other[ei,k],other[ei,k]-base_rms[k],delta[ei,k],rel[ei,k],
                   share[ei,k] if ei<8 else "",med[ei,k],band[0,ei,k],band[1,ei,k])


def figure_title(meta,cohort,stage):
    n=meta["n_all"] if cohort=="all" else meta["n_iqr"]
    co="all selected held-out fields" if cohort=="all" else "original IQR-retained subset"
    method="training-mean masking" if meta["method"]=="mean" else "whole-field permutation"
    return f"Fixed checkpoint {meta['epoch']} · {stage.replace('_',' ')} · {method}\n{co} (n={n:,})"


def values(rows,stage,cohort,cases,metric,effects):
    lut={(r["case"],r["target"],r["effect"]):float(r[metric]) if r[metric]!="" else np.nan
         for r in rows if r["stage"]==stage and r["cohort"]==cohort}
    return np.array([[[lut.get((c,t,e),np.nan) for c in cases] for e in effects]
                       for t in TARGETS])


def signed_label(v):
    if v==0:
        return "0"
    if abs(v)<.005:
        return f"{v:+.1g}"
    return f"{v:+.2f}"


def overview(rows,meta,cohort,stage,out):
    vals=values(rows,stage,cohort,["pooled"],"importance_share_pct",SINGLES)[:,:,0]
    fig,axs=plt.subplots(2,2,figsize=(9,6.2),layout="constrained")
    for k,ax in enumerate(axs.flat):
        y=np.arange(8)
        v=vals[k]
        ax.barh(y,np.nan_to_num(v),color=[FIGURE_STYLE["streamtube_color"] if j in BLOCKS["streamtube_block"]
                                        else FIGURE_STYLE["fixed_color"] for j in y])
        if not np.isfinite(v).any():
            ax.text(.5,.5,"No positive total increase",ha="center",transform=ax.transAxes)
        for j,w in enumerate(v):
            if np.isfinite(w): ax.text(w+1,j,f"{w:.1f}",va="center",fontsize=8)
        ax.set(yticks=y,yticklabels=LABELS,xlim=(0,113),title=TARGET_LABELS[k],
               xlabel="Share of positive squared-error increase (%)")
        ax.set_xticks([0,25,50,75,100]); ax.invert_yaxis()
        ax.grid(axis="x",alpha=.2)
    fig.suptitle(FIGURE_STYLE["contribution_title"]+"\n"+figure_title(meta,cohort,stage))
    fig.supxlabel("Orange: refreshed streamtube channels · grey: fixed channels",fontsize=9)
    save(fig,out,f"01_Channel_Contribution_{stage}_{cohort}")


def heatmaps(rows,meta,cohort,stage,out,metric,effects,title,stem,labels,positive=False):
    z=values(rows,stage,cohort,CASES,metric,effects)
    fig,axs=plt.subplots(2,2,figsize=(13,7.4 if len(effects)>2 else 4.5),layout="constrained")
    for k,ax in enumerate(axs.flat):
        panel=z[k]
        cap=max(1e-6,float(np.nanmax(np.abs(panel))) if np.any(np.isfinite(panel)) else 1.)
        norm=plt.Normalize(0,100) if positive else TwoSlopeNorm(vmin=-cap,vcenter=0,vmax=cap)
        im=ax.imshow(panel,cmap=FIGURE_STYLE["cmap_contribution"] if positive else FIGURE_STYLE["cmap_delta"],
                     norm=norm,aspect="auto")
        ax.set(xticks=np.arange(12),xticklabels=[group_label(c) for c in CASES],
               yticks=np.arange(len(labels)),yticklabels=labels,title=TARGET_LABELS[k])
        ax.tick_params(axis="x",rotation=40,labelsize=8)
        for i in range(panel.shape[0]):
            for j in range(panel.shape[1]):
                v=panel[i,j]
                if not np.isfinite(v): continue
                col=im.cmap(norm(v))[:3]
                ink="black" if .299*col[0]+.587*col[1]+.114*col[2]>.55 else "white"
                ax.text(j,i,f"{v:.1f}" if positive else signed_label(v),ha="center",va="center",
                        fontsize=6.4 if not positive else 7, color=ink)
        for p in (2.5,5.5,8.5): ax.axvline(p,color="white",alpha=.7,lw=1)
        fig.colorbar(im,ax=ax,shrink=.83,label="Share (%)" if positive else "Error change (pp)")
    fig.suptitle(title+"\n"+figure_title(meta,cohort,stage))
    note=" · blank: no positive total increase or no retained fields" if positive else ""
    fig.supxlabel(r"Variance of $\ln K$ / cells per $\lambda$"+note,fontsize=9)
    save(fig,out,f"{stem}_{stage}_{cohort}")


def comparison_plots(rows,meta,cohort,out):
    stages=meta["stages"]
    if len(stages)<2: return
    effects=["ch5","ch6","ch7","streamtube_block"]
    labels=[*LABELS[4:7],"All three jointly"]
    raw=np.stack([values(rows,s,cohort,["pooled"],"rms_change_pp",effects)[:,:,0] for s in stages])
    fig,axs=plt.subplots(2,2,figsize=(11,6.3),layout="constrained")
    x=np.arange(len(stages))
    for k,ax in enumerate(axs.flat):
        for j,label in enumerate(labels):
            ax.plot(x,raw[:,k,j],marker="o",label=label,lw=1.4)
        ax.axhline(0,color=".4",lw=.7)
        ax.set(xticks=x,xticklabels=[s.replace("_","\n") for s in stages],title=TARGET_LABELS[k],
               ylabel="RMS error change (pp)")
        ax.grid(axis="y",alpha=.2)
    axs.flat[0].legend(fontsize=8)
    fig.suptitle(f"Streamtube-channel reliance across input stages · checkpoint {meta['epoch']} frozen\n"
                 "Unperturbed geometry refreshed before ablation · not a training-epoch history")
    save(fig,out,f"04_Streamtube_Reliance_Across_Stages_{cohort}")

    base=np.stack([values(rows,s,cohort,CASES,"baseline_rms_pct",["ch1"])[:,0] for s in stages])
    fig,axs=plt.subplots(2,2,figsize=(12,6.4),layout="constrained")
    for k,ax in enumerate(axs.flat):
        for si,s in enumerate(stages):
            ax.plot(np.arange(12),base[si,k],marker="o",lw=1.2,label=s.replace("_"," "))
        ax.set(xticks=np.arange(12),xticklabels=[group_label(c) for c in CASES],
               title=TARGET_LABELS[k],ylabel="Unperturbed RMS error (%)")
        ax.tick_params(axis="x",rotation=35)
        ax.grid(alpha=.18)
    axs.flat[0].legend(fontsize=7)
    fig.suptitle(f"Unperturbed accuracy across input stages · fixed epoch {meta['epoch']} weights and normalization")
    save(fig,out,f"05_Baseline_Across_Stages_{cohort}")

    # Compare the joint block across all groups as well as across stages,
    # on a fixed per-target color scale.
    block=np.stack([values(rows,s,cohort,CASES,"rms_change_pp",["streamtube_block"])[:,0]
                    for s in stages],axis=1)
    fig,axs=plt.subplots(2,2,figsize=(13,6),layout="constrained")
    for k,ax in enumerate(axs.flat):
        panel=block[k]
        cap=max(1e-6,float(np.nanmax(np.abs(panel))) if np.any(np.isfinite(panel)) else 1.)
        norm=TwoSlopeNorm(vmin=-cap,vcenter=0,vmax=cap)
        im=ax.imshow(panel,cmap=FIGURE_STYLE["cmap_delta"],norm=norm,aspect="auto")
        ax.set(xticks=np.arange(12),xticklabels=[group_label(c) for c in CASES],
               yticks=np.arange(len(stages)),yticklabels=[s.replace("_"," ") for s in stages],
               title=TARGET_LABELS[k])
        ax.tick_params(axis="x",labelrotation=40,labelsize=8)
        for i,j in np.ndindex(panel.shape):
            v=panel[i,j]
            if not np.isfinite(v): continue
            col=im.cmap(norm(v))[:3]
            ink="black" if .299*col[0]+.587*col[1]+.114*col[2]>.55 else "white"
            ax.text(j,i,signed_label(v),ha="center",va="center",fontsize=7,color=ink)
        for p in (2.5,5.5,8.5): ax.axvline(p,color="white",alpha=.7,lw=1)
        fig.colorbar(im,ax=ax,shrink=.85,label="RMS error change (pp)")
    fig.suptitle(f"Reliance on all three streamtube channels jointly · fixed epoch {meta['epoch']}\n"
                 f"{cohort.upper()} cohort · variance / cells per correlation length")
    save(fig,out,f"06_Streamtube_Block_By_Group_Across_Stages_{cohort}")


def plot_all(out,cohort):
    rows=read_csv(out/"Channel_Importance.csv")
    meta=json_read(out/"Channel_Importance_Setup.json")
    if cohort=="iqr" and meta["n_iqr"]==0:
        raise ValueError("No selected fields in the retained cohort.")
    for stage in meta["stages"]:
        overview(rows,meta,cohort,stage,out)
        heatmaps(rows,meta,cohort,stage,out,"importance_share_pct",SINGLES,
                 FIGURE_STYLE["contribution_title"]+" by group","02_Channel_Contribution_By_Group",LABELS,True)
        heatmaps(rows,meta,cohort,stage,out,"median_paired_change_pp",SINGLES,
                 FIGURE_STYLE["delta_title"],"03_Paired_Error_Change_By_Group",LABELS)
        heatmaps(rows,meta,cohort,stage,out,"median_paired_change_pp",tuple(BLOCKS),
                 "Joint channel-block masking · median paired change","03b_Block_Reliance_By_Group",
                 ["Streamtube (3)","Fixed (5)"])
    comparison_plots(rows,meta,cohort,out)


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path,help="Completed run with Model_best.pth and archived geometry.")
    p.add_argument("dataset",type=Path,help="Original 12-group Manuscript_Data.")
    p.add_argument("--output",type=Path,help="Default: separate output folder under the run.")
    p.add_argument("--study",choices=("final","geometry","retraces"),default="final",
                   help="Final: selected archived geometry; geometry: also straight + any other saved geometries; "
                        "retraces: also straight and fresh iterative updates with frozen weights.")
    p.add_argument("--retraces",type=int,default=2)
    p.add_argument("--method",choices=METHODS,default="mean",
                   help="Mean: training-mean masking (same method as prior figures); "
                        "permute: shuffle whole channel fields within a group.")
    p.add_argument("--repeats",type=int,default=3,help="Permutation draws; mean masking always uses one.")
    p.add_argument("--per-group",type=int,default=100,help="Number of test fields per group; 100 uses all.")
    p.add_argument("--seed",type=int,default=2701)
    p.add_argument("--device",choices=("cpu","mps","cuda"),default="cpu")
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--workers",type=int,default=1,help="CPU workers for fresh streamtube traces only.")
    p.add_argument("--cohort",choices=("all","iqr"),default="all",
                   help="Which fixed cohort to plot; CSVs contain both.")
    p.add_argument("--plot-only",action="store_true",help="Regenerate figures from saved CSVs; no model evaluation.")
    a=p.parse_args()
    if min(a.repeats,a.per_group,a.batch,a.threads,a.workers)<1 or not (0<=a.retraces<=8) or a.seed<0:
        p.error("Invalid count, retrace count, or seed.")
    if a.method=="permute" and a.per_group<2:
        p.error("Permutation requires at least two fields per group.")
    a.output=(a.output or a.run/f"Channel_Importance_{a.study}_{a.method}").resolve()
    return a


def main():
    a=parse()
    out=a.output
    if a.plot_only:
        plot_all(out,a.cohort)
        print(out); return
    out.mkdir(parents=True,exist_ok=True)
    model=FrozenModel(a)
    # Retained alternate geometry directories are a diagnostic (same final
    # weights and normalization), not the actual weights at those epochs.
    a.extra_geometries=[]
    if a.study=="geometry":
        for d in a.run.glob("Geometry_*"):
            try: e=int(d.name.split("_")[-1])
            except ValueError: continue
            if e!=model.geometry and all((d/f"{c}.npy").is_file() for c in CASES):
                a.extra_geometries.append(e)
        a.extra_geometries.sort()
    started=time.monotonic()
    stages={}
    choices=[]
    repeat_count=1 if a.method=="mean" else a.repeats
    pool_cm=ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context("spawn")) if a.study=="retraces" and a.workers>1 else nullcontext()
    with pool_cm as pool:
        for ci,c in enumerate(CASES):
            population=np.asarray(model.data.cases[c][0]["test"])
            if len(population)<a.per_group:
                raise ValueError(f"{c} has {len(population)} eligible test fields, below --per-group {a.per_group}.")
            rng=np.random.default_rng(np.random.SeedSequence([a.seed,ci]))
            selected=np.sort(rng.choice(population,a.per_group,replace=False)) if len(population)>a.per_group else np.sort(population)
            mask=model.retained_flags(c,selected)
            choices.extend((c,int(i)+1,int(i),bool(m)) for i,m in zip(selected,mask))
            x,final,refs=model.group(c,selected)
            donors=donor_maps(len(x),repeat_count,np.random.SeedSequence([a.seed,ci,1])) if a.method=="permute" else [None]
            for stage,raw,base,fraction in stage_inputs(model,a,c,selected,x,final,refs,pool):
                if base is None: base,_=model.predict(raw,refs)
                if stage==model.saved_label:
                    reference=np.stack([model.recorded[c,int(i)+1] for i in selected])
                    if not np.allclose(base[:,:3],reference,rtol=.025,atol=.08):
                        raise ValueError(f"Unperturbed checkpoint does not reproduce saved errors in {c}.")
                scores=np.empty((repeat_count,len(EFFECTS),len(selected),len(TARGETS)))
                for r,donor in enumerate(donors):
                    for ei,ch in enumerate(EFFECTS.values()):
                        if donor is None and np.all(raw[:,list(ch)]==model.mu[list(ch)][None,:,None,None]):
                            scores[r,ei]=base
                        else:
                            scores[r,ei],_=model.predict(perturb(raw,ch,model.mu,donor),refs)
                stages.setdefault(stage,{})[c]=(selected,mask,base,scores,fraction)
                b=rms(base)
                print(f"{c} · {stage} · {len(selected)} fields · baseline head/qx/qy {b[0]:.3f}/{b[1]:.3f}/{b[2]:.3f}%"
                      f" · elapsed {(time.monotonic()-started)/60:.1f} min",flush=True)
    write_csv(out/"Selected_Fields.csv",("case","id","row","iqr_retained"),choices)
    rows=[]
    fields=[]
    for stage,groups in stages.items():
        for c,(selected,mask,base,pert,fraction) in groups.items():
            for cohort,keep in (("all",np.ones(len(mask),bool)),("iqr",mask)):
                if keep.any(): rows.extend(summarize_rows(stage,cohort,c,base[keep],pert[:,:,keep,:]))
            for i,r in enumerate(selected):
                for rep in range(repeat_count):
                    for ei,effect in enumerate(EFFECTS):
                        for k,target in enumerate(TARGETS):
                            fields.append((stage,c,int(r)+1,bool(mask[i]),target,effect,rep+1,
                                           base[i,k],pert[rep,ei,i,k],pert[rep,ei,i,k]-base[i,k],
                                           fraction[i] if fraction is not None else ""))
        for cohort in ("all","iqr"):
            kept=[(b[m] if cohort=="iqr" else b,
                   p[:,:,m,:] if cohort=="iqr" else p) for _,m,b,p,_ in groups.values()]
            b=np.concatenate([v[0] for v in kept],axis=0)
            p=np.concatenate([v[1] for v in kept],axis=2)
            if len(b): rows.extend(summarize_rows(stage,cohort,"pooled",b,p))
    write_csv(out/"Channel_Importance.csv",SUMMARY_COLS,rows)
    write_csv(out/"Channel_Field_Errors.csv",
              ("stage","case","id","iqr_retained","target","effect","repeat","baseline_error_pct",
               "perturbed_error_pct","paired_change_pp","clean_retrace_complete_fraction"),fields)
    ordered=["straight"] if "straight" in stages else []
    ordered+=sorted(s for s in stages if s.startswith("fresh_retrace_"))
    ordered+=sorted(s for s in stages if s.startswith("saved_geometry_"))
    meta={"checkpoint":str(a.run/"Model_best.pth"),"checkpoint_sha256":digest(a.run/"Model_best.pth"),
          "epoch":model.epoch,"archived_geometry_epoch":model.geometry,"stages":ordered,
          "method":a.method,"permutation_repeats":repeat_count,"per_group":a.per_group,
          "seed":a.seed,"n_all":len(choices),"n_iqr":sum(1 for row in choices if row[-1]),
          "channel_order":NAMES,"checkpoint_channel_means":model.mu.tolist(),
          "checkpoint_channel_stds":model.sd.tolist(),"study":a.study,
          "raw_metric":"Per-realization relative L2 errors (%); combined flux uses both interior components.",
          "contribution":"Normalize positive mean squared-relative-error increments over the eight single-channel effects only.",
          "paired_change":"Median and pointwise percentiles across realizations of the perturbed minus baseline error, averaged over permutation repeats.",
          "cohort":"Test fields; original full-group qx/qy Tukey fences, fixed across all perturbations and stages.",
          "geometry_study":"Weights and normalization fixed. Perturb only the direct forward pass; no retracing after perturbation.",
          "blocks":"Jointly mask or permute 3 refreshed and 5 fixed channels; block values are not additive.",
          "seconds":time.monotonic()-started}
    (out/"Channel_Importance_Setup.json").write_text(json.dumps(meta,indent=2)+"\n")
    plot_all(out,a.cohort)
    print(out,flush=True)


if __name__=="__main__":
    main()
