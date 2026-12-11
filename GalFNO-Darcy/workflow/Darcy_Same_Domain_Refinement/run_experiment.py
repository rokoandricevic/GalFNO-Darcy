#!/usr/bin/env python3
"""Fixed inference with checkpoint 239: straight start, exactly two retraces."""
import argparse
import csv
import time
import sys
import multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import numpy as np
from experiments import (EPOCH,RETRACES,METRICS,DEFAULT_RUN,TRAIN_DATA,ORIGINAL_45,
                         exp_dir,data_root,check_new_seeds,setup_case,array,read,digest)
from darcy_preparation import array_shapes,write_json

def adapt_large_grid(trainer,net,torch):
    """Extend the transform matrices, preserve the three learned detail levels.

    This changes grid-dependent numerical operations only. No learned weights,
    checkpoint normalization or kernel slots are added, removed or overwritten.
    The original-grid forward path is retained.
    """
    w=trainer.hrvoje_wavelet
    if any(not hasattr(w,name) for name in ("BANK","_wavelet_bank","wavedec_to","dwt2","COARSE")):
        raise RuntimeError("Expected the joint-run db4 module; use the original archived trainer snapshot.")
    if tuple(w.COARSE)!=(16,8) or any(len(layer.fine)!=9 for layer in net.layers):
        raise RuntimeError("Unexpected number of learned wavelet levels.")
    if 256 not in w.BANK:
        w.BANK.update(w._wavelet_bank(sizes=(256,)))
    original=w.wavedec_to
    def three_levels(x):
        shape=tuple(x.shape[-2:])
        if shape==(128,64):
            return original(x)
        if shape!=(256,128):
            raise ValueError("Expected the original or the new 256 x 128 internal x,y grid.")
        details=[]
        cur=x
        for _ in range(3):
            ll,lh,hl,hh=w.dwt2(cur)
            details.append((lh,hl,hh));cur=ll
        if tuple(cur.shape[-2:])!=(32,16):
            raise RuntimeError("Unexpected coarse shape on enlarged grid.")
        return cur,details
    w.wavedec_to=three_levels
    # Strict checkpoint loading is done at the original 128 x 64 grid first.
    # These are deterministic registered buffers, not trained parameters.
    x=(torch.arange(256,dtype=net.h0.dtype,device=net.h0.device)+.5)/256
    net.h0=1-x
    net.envelope=4*x*(1-x)
    return "three original db4 levels; 256-point deterministic transform; head buffers regenerated"

def load_model(run,torch,exp,device):
    for name in ("train_darcy_manuscript.py","hrvoje_wavelet.py","tube_faces.py"):
        if not (run/name).is_file():
            raise FileNotFoundError(f"Missing archived trainer snapshot: {run/name}")
    sys.path.insert(0,str(run))
    import train_darcy_manuscript as trainer
    path=run/"Model_best.pth"
    ck=torch.load(path,map_location="cpu",weights_only=True)
    summary=read(run/"Summary.json")
    for key in ("epoch","geometry_epoch","stage"):
        if ck[key]!=summary[key]:raise ValueError(f"Checkpoint/summary mismatch: {key}")
    if ck["epoch"]!=EPOCH or ck["stage"]!="physics" or ck["geometry_epoch"]!=150:
        raise ValueError("Expected selected checkpoint 239, physics phase, archived geometry 150.")
    if not callable(getattr(trainer.tube_faces,"worker_on_grid",None)):
        raise ValueError("Use the joint-run version of tube_faces.py.")
    net=trainer.GalFNO()
    net.load_state_dict(ck["state"],strict=True)
    if not (torch.isfinite(net.mu).all() and torch.isfinite(net.sd).all() and (net.sd>0).all()):
        raise ValueError("Invalid checkpoint normalization.")
    net.eval().requires_grad_(False)
    # Verify the larger-grid adaptation preserves the actual frozen state;
    # only h0 and envelope may change shape.
    note="Original forward implementation"
    if exp=="B":
        note=adapt_large_grid(trainer,net,torch)
        for k,v in net.state_dict().items():
            if k not in ("h0","envelope") and not torch.equal(v,ck["state"][k]):
                raise RuntimeError(f"Checkpoint state changed unexpectedly: {k}")
    net=net.to(device)
    return trainer,net,path,note

def store(out,n,meta):
    shapes=array_shapes(meta["grid_ny_nx"])
    names=("Head","Qx_over_U","Qy_over_U")
    return tuple(np.lib.format.open_memmap(out/f"{name}.npy",mode="w+",dtype=np.float32,
                   shape=(n,*shapes[key])) for name,key in zip(names,("Head","Qx","Qy")))

def predict(trainer,net,torch,device,folder,m,rows,out,batch,workers):
    n=len(rows);ny,nx=m["grid_ny_nx"];shapes=array_shapes((ny,nx))
    inputs=array(folder,"Inputs",m["n"],m)
    stage_dirs=[out/"Stage_0",out/"Stage_1",out]
    for d in stage_dirs[:2]:d.mkdir()
    pred=[store(d,n,m) for d in stage_dirs]
    fractions=np.empty((2,n));neural=np.zeros(3);reconstruct=np.zeros(2)
    pool=(ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"))
          if workers>1 else nullcontext())
    start_total=time.perf_counter()
    with pool as pool,torch.inference_mode():
        for start in range(0,n,batch):
            stop=min(start+batch,n); inds=[r[1] for r in rows[start:stop]]
            x=inputs[inds].copy()
            if not np.isfinite(x).all():raise ValueError("Nonfinite input")
            for k in range(3):
                t=time.perf_counter()
                values=tuple(v.cpu().numpy() for v in net(torch.from_numpy(x).to(device)))
                neural[k]+=time.perf_counter()-t
                for dest,v,key in zip(pred[k],values,("Head","Qx","Qy")):
                    if v.shape!=(len(inds),*shapes[key]) or not np.isfinite(v).all():
                        raise RuntimeError(f"Incorrect output at pass {k+1}: {key}, {v.shape}")
                    dest[start:stop]=v
                if k==2:break
                jobs=[(m["dx"],m["dy"],y,qx,qy) for y,qx,qy in zip(x[:,0],values[1],values[2])]
                t=time.perf_counter()
                traces=list(pool.map(trainer.trace_job,jobs) if pool else map(trainer.trace_job,jobs))
                reconstruct[k]+=time.perf_counter()-t
                g=np.stack([z[0] for z in traces]);f=np.asarray([z[1] for z in traces])
                if g.shape!=(len(inds),3,ny,nx) or not np.isfinite(g).all() or not np.all((f>=0)&(f<=1)):
                    raise RuntimeError("The archived tracer did not return valid channels on the requested grid.")
                fractions[k,start:stop]=f;x[:,4:7]=g
            print(f"Completed two retraces: {stop}/{n}",flush=True)
    for stage in pred:
        for a in stage:a.flush()
    return pred,fractions,dict(neural_pass_seconds=neural.tolist(),reconstruction_seconds=reconstruct.tolist(),
          total_inference_seconds=time.perf_counter()-start_total)

def score(trainer,torch,folder,m,rows,pred,frac,out,batch):
    refs=[array(folder,k,m["n"],m) for k in ("Head","Qx","Qy")]
    dx,dy,u=m["dx"],m["dy"],m["U"];n=len(rows)
    err=np.empty((3,n,3));mass=np.empty((3,n,3))
    # Only now access the FiPy values; predictions have already been saved.
    with torch.inference_mode():
        for i in range(0,n,batch):
            end=min(n,i+batch);ids=[row for _,row,_ in rows[i:end]]
            r=(torch.from_numpy(np.array(refs[0][ids])),torch.from_numpy(np.array(refs[1][ids]/u)),
               torch.from_numpy(np.array(refs[2][ids]/u)))
            for k,stage in enumerate(pred):
                p=tuple(torch.from_numpy(np.array(a[i:end])) for a in stage)
                err[k,i:end]=trainer.relative(p,r).numpy()
                # Physical fluxes; volume balance normalized by the mean absolute
                # west/east total throughflow for a directly comparable diagnostic.
                qx=p[1].numpy().astype(float)*u;qy=p[2].numpy().astype(float)*u
                west=qx[:,:,0].sum(axis=1)*dy;east=qx[:,:,-1].sum(axis=1)*dy
                total=np.maximum(.5*(abs(west)+abs(east)),1e-20)
                div=dy*np.diff(qx,axis=2)+dx*np.diff(qy,axis=1)
                mass[k,i:end,0]=100*abs(west-east)/total
                mass[k,i:end,1]=100*np.sqrt(np.mean(div**2,axis=(1,2)))/total
                # Equivalent conductivity of the domain from the two boundary flows.
                keff=.5*(west+east)*(m["domain"][0]/m["domain"][1]) # Delta h = 1
                qref=r[1].numpy().astype(float)*u
                kref=.5*dy*(qref[:,:,0].sum(axis=1)+qref[:,:,-1].sum(axis=1))*(m["domain"][0]/m["domain"][1])
                mass[k,i:end,2]=100*abs(keff-kref)/np.maximum(abs(kref),1e-20)
    if not np.isfinite(err).all() or not np.isfinite(mass).all():raise ValueError("Nonfinite scores")
    q1,q3=np.percentile(err[2,:,1:],[25,75],axis=0);lo=q1-1.5*(q3-q1);hi=q3+1.5*(q3-q1)
    keep=np.all((err[2,:,1:]>=lo)&(err[2,:,1:]<=hi),axis=1)
    fields=("case","id","source_row","prediction_row","gstools_seed","retraces",*METRICS,
            "boundary_imbalance_pct","cell_net_outflow_rms_pct_of_throughflow","keff_relative_error_pct",
            "retrace_1_complete_fraction","retrace_2_complete_fraction","iqr_retained")
    with (out/"Stage_Metrics.csv").open("w",newline="") as f, (out/"Final_Metrics.csv").open("w",newline="") as g:
        w=csv.writer(f);v=csv.writer(g);w.writerow(fields);v.writerow(fields)
        for k in range(3):
            for i,(id_,row,seed) in enumerate(rows):
                rec=(m["case"],id_,row,i,seed,k,*err[k,i],*mass[k,i],
                     frac[0,i] if k>=1 else "",frac[1,i] if k>=2 else "",int(keep[i]))
                w.writerow(rec)
                if k==2:v.writerow(rec)
    def stats(k,mask):
        return dict(n=int(mask.sum()),rms_pct=np.sqrt(np.mean(err[k,mask]**2,axis=0)).tolist(),
             median_pct=np.median(err[k,mask],axis=0).tolist(),p95_pct=np.percentile(err[k,mask],95,axis=0).tolist(),
             conservation_median_pct=np.median(mass[k,mask],axis=0).tolist(),
             conservation_p95_pct=np.percentile(mass[k,mask],95,axis=0).tolist())
    return dict(scores=stats(2,np.ones(n,bool)),scores_iqr=stats(2,keep) if keep.any() else None,
          stage_scores=[dict(retraces=k,all=stats(k,np.ones(n,bool)),iqr=stats(k,keep) if keep.any() else None) for k in range(3)],
          iqr_fences_flux_pct=[lo.tolist(),hi.tolist()],retained_ids=[rows[i][0] for i in np.flatnonzero(keep)],
          retrace_completion_mean=frac.mean(axis=1).tolist(),
          retrace_completion_p05=np.percentile(frac,5,axis=1).tolist())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment",choices=("A","B","C"),required=True)
    p.add_argument("--smoke-test",action="store_true")
    p.add_argument("--run",type=Path,default=DEFAULT_RUN)
    p.add_argument("--dataset",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--training-data",type=Path,default=TRAIN_DATA)
    p.add_argument("--prior-data",type=Path,default=ORIGINAL_45)
    p.add_argument("--device",choices=("auto","cpu","mps","cuda"),default="auto")
    p.add_argument("--batch",type=int)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    if a.experiment=="C" and a.smoke_test:p.error("C is a full existing held-out control.")
    batch=a.batch or (1 if a.experiment=="B" else 4)
    if batch<1 or a.workers<1:p.error("Positive batch size and workers required.")
    if a.experiment!="C":check_new_seeds(a.training_data,a.prior_data)
    dataset=(a.dataset or (a.training_data if a.experiment=="C" else data_root(a.experiment,a.smoke_test))).resolve()
    folder,m,rows=setup_case(dataset,a.experiment,a.smoke_test)
    import torch
    torch.set_num_threads(4)
    device=torch.device(a.device if a.device!="auto" else "mps" if torch.backends.mps.is_available()
                         else "cuda" if torch.cuda.is_available() else "cpu")
    trainer,net,path,note=load_model(a.run.resolve(),torch,a.experiment,device)
    out=(a.output or exp_dir(a.experiment,a.smoke_test)/"Predictions").resolve()
    out.mkdir(parents=True,exist_ok=False)
    print(f"{a.experiment}: {m['grid_ny_nx']}, checkpoint 239, frozen parameters, two retraces, {device}",flush=True)
    pred,frac,timing=predict(trainer,net,torch,device,folder,m,rows,out,batch,a.workers)
    scores=score(trainer,torch,folder,m,rows,pred,frac,out,batch)
    report=dict(experiment=a.experiment,smoke_test=a.smoke_test,case=m["case"],n=len(rows),grid_ny_nx=m["grid_ny_nx"],
        domain_in_lambda=m["domain_in_lambda"],checkpoint=str(path),checkpoint_sha256=digest(path),
        epoch=EPOCH,geometry_epoch=150,retraces=RETRACES,splits_sha256=digest(dataset/"Splits.csv"),
        source_split="test" if a.experiment=="C" else "inference",dx=m["dx"],dy=m["dy"],U=m["U"],
        metric_order=list(METRICS),device=str(device),batch=batch,workers=a.workers,adaptation=note,
        normalization="Checkpoint 239 training means and standard deviations; unchanged",
        timing=timing,**scores)
    write_json(out/"Final_Summary.json",report)
    for stage in report["stage_scores"]:print(f"Retraces {stage['retraces']}: {stage['all']['rms_pct']}",flush=True)
    print(f"Saved results: {out}",flush=True)
if __name__=="__main__":main()
