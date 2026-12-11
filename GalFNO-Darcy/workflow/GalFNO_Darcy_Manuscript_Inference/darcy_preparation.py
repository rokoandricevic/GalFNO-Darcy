#!/usr/bin/env python3
"""Prepare the 12-case GalFNO Darcy manuscript dataset locally.

Dependencies: numpy, matplotlib, gstools==1.7.0, fipy==4.0.3.
See --help for staged runs, smoke mode, and optional variance-4 inference.
"""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
os.environ["FIPY_SOLVERS"] = "scipy"

import argparse
import csv
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

NX, NY = 128, 64
CHANNELS = ["Y","dY/dx","dY/dy","Yeff","T","dT/dx","dT/dy","S"]
VAR_COUNTS = ((.25,1000),(1.,2000),(2.,3000),(3.,4000))
ARRAYS = {"Y":(NY,NX),"Head":(NY,NX),"Qx":(NY,NX+1),
          "Qy":(NY+1,NX),"Inputs":(8,NY,NX)}
RECORD = ("id","row","split","seed","mean_Y","variance_Y",
          "west_discharge","east_discharge","max_cell_relative","max_section_relative")


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def configure(a):
    if a.inference_count:
        return [make_case(13,4.,4,a.inference_count,a,inference=True)]
    design = []
    for i,(var,n) in enumerate(VAR_COUNTS):
        for j,r in enumerate((2,4,8)):
            design.append(make_case(i*3+j+1,var,r,8 if a.smoke_test else n,a))
    # Check uniqueness of the actual 32-bit seeds sent to GSTools.
    seeds = [s for c in design for s in c["seeds"]]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seed collision; choose another --seed before generating data.")
    return design


def make_case(index,var,r,n,a,inference=False):
    dx = a.correlation_length/r
    offsets = np.random.SeedSequence([a.seed,index,0]).generate_state(n)
    # Distinct seed per field, with independent case-specific streams.
    order = np.random.default_rng(np.random.SeedSequence([a.seed,index,1])).permutation(n)+1
    v = 2 if a.smoke_test else 100
    split = {"inference":order.tolist()} if inference else dict(
        train=order[:-2*v].tolist(),validation=order[-2*v:-v].tolist(),test=order[-v:].tolist())
    return dict(case=f"var_{var:g}_r{r}".replace(".","p"), variance=var,cells_per_lambda=r,
                grid_ny_nx=[NY,NX],lambda_integral_scale=a.correlation_length,
                domain_in_lambda=[NX/r,NY/r],domain=[NX*dx,NY*dx],dx=dx,dy=dx,
                U=1/(NX*dx),n=n,split_ids=split,seeds=[int(s) for s in offsets],
                channel_order=CHANNELS,face_order="qx positive east, qy positive north",
                flux_scale="Qx and Qy are unscaled; divide by the per-case U for q/U",
                mean_log_conductivity=0.,head_west=1.,head_east=0.,
                generator="GSTools Gaussian RandMeth, 2000 modes",
                covariance="variance * exp(-pi*r^2/(4*lambda^2))")


def open_array(folder,key,c,create=False):
    p=folder/(key+".npy")
    shape=(c["n"],*ARRAYS[key])
    if not p.exists():
        if not create: raise FileNotFoundError(p)
        return np.lib.format.open_memmap(p,mode="w+",dtype="<f4",shape=shape)
    a=np.load(p,mmap_mode="r+" if create else "r",allow_pickle=False)
    if a.shape!=shape or a.dtype!=np.float32:
        raise ValueError(f"Unexpected array format: {p}")
    return a


def state(folder,stage):
    p=folder/(stage+"_progress.json")
    return json.loads(p.read_text())["completed_rows"] if p.exists() else 0


def flush(folder,stage,n,*arrays):
    for a in arrays: a.flush()
    write_json(folder/(stage+"_progress.json"),{"completed_rows":n})


def setup(root,design,args):
    root.mkdir(parents=True,exist_ok=True)
    signature=dict(seed=args.seed,smoke=args.smoke_test,
                   cases=[{k:v for k,v in c.items() if k not in ("seeds","split_ids")} for c in design])
    p=root/"Manifest.json"
    if p.exists() and json.loads(p.read_text())!=signature:
        raise ValueError("Existing dataset uses different options. Use a new --output folder.")
    write_json(p,signature)
    for c in design:
        d=root/c["case"];d.mkdir(exist_ok=True)
        write_json(d/"Dataset_Metadata.json",c)
    with (root/"Splits.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(("case","split","id","row","gstools_seed"))
        for c in design:
            for split,ids in c["split_ids"].items():
                w.writerows((c["case"],split,i,i-1,c["seeds"][i-1]) for i in ids)


def init_worker(c,stage,path):
    global C, SRF, XY, SOLVER, Y
    C=c
    dx=c["dx"]
    if stage=="generate":
        import gstools as gs
        cov=gs.Gaussian(dim=2,var=c["variance"],integral_scale=c["lambda_integral_scale"],nugget=0.)
        SRF=gs.SRF(cov,mean=0.,generator="RandMeth",mode_no=2000)
        XY=((np.arange(NX)+.5)*dx,(np.arange(NY)+.5)*dx)
    else:
        Y=np.load(path,mmap_mode="r")
        SOLVER=Reference(dx,c["dy"])
        SOLVER.check()


def generate_one(i):
    y=np.asarray(SRF.structured(XY,seed=C["seeds"][i]).T,dtype=np.float32)
    if y.shape!=(NY,NX) or not np.isfinite(y).all(): raise ValueError(f"Invalid Y at row {i}")
    return y


class Reference:
    def __init__(self,dx,dy):
        import fipy
        from fipy.solvers.scipy import LinearLUSolver
        self.dx,self.dy=dx,dy
        mesh=fipy.Grid2D(dx=dx,dy=dy,nx=NX,ny=NY)
        self.k=fipy.CellVariable(mesh=mesh,value=1.)
        self.h=fipy.CellVariable(mesh=mesh,value=.5)
        self.h.constrain(1.,mesh.facesLeft)
        self.h.constrain(0.,mesh.facesRight)
        self.eq=fipy.DiffusionTerm(coeff=self.k.harmonicFaceValue)==0
        self.lu=LinearLUSolver(tolerance=1e-12,iterations=20)
        self.ramp=np.broadcast_to(1-(np.arange(NX)+.5)/NX,(NY,NX))

    def solve(self,k):
        dx,dy=self.dx,self.dy
        self.k.setValue(k.ravel());self.h.setValue(self.ramp.ravel())
        self.eq.solve(var=self.h,solver=self.lu)
        h=np.asarray(self.h.value).reshape(NY,NX).copy()
        qx=np.empty((NY,NX+1));qy=np.zeros((NY+1,NX))
        qx[:,1:-1]=-2*np.diff(h,axis=1)/(dx*(1/k[:,1:]+1/k[:,:-1]))
        qy[1:-1]=-2*np.diff(h,axis=0)/(dy*(1/k[1:]+1/k[:-1]))
        qx[:,0]=2*k[:,0]*(1-h[:,0])/dx
        qx[:,-1]=2*k[:,-1]*h[:,-1]/dx
        flow=dy*qx.sum(axis=0)
        net=dy*np.diff(qx,axis=1)+dx*np.diff(qy,axis=0)
        if not (np.isfinite(h).all() and np.isfinite(flow).all() and np.isfinite(net).all()
                and flow[0]>0 and h.min()>=-1e-9 and h.max()<=1+1e-9):
            raise RuntimeError("Invalid FiPy solution")
        cell=float(np.max(abs(net))/flow[0]);section=float(np.max(abs(flow-flow[0]))/flow[0])
        if max(cell,section)>1e-8: raise RuntimeError(f"FiPy balance failed: {cell:g}, {section:g}")
        return h,qx,qy,(float(flow[0]),float(flow[-1]),cell,section)

    def check(self):
        for k in (np.full(NX,3.),np.where(np.arange(NX)<NX//2,.2,3.)):
            h,qx,qy,_=self.solve(np.broadcast_to(k,(NY,NX)))
            r=self.dx/k;q=1/r.sum()
            np.testing.assert_allclose(h,np.broadcast_to(1-q*(r.cumsum()-r/2),h.shape),rtol=0,atol=1e-9)
            np.testing.assert_allclose(qx,q,rtol=0,atol=1e-9)
            np.testing.assert_allclose(qy,0,rtol=0,atol=1e-9)


def solve_one(i):
    y=Y[i].astype(float)
    try:
        h,qx,qy,metrics=SOLVER.solve(np.exp(y))
    except Exception as exc:
        raise RuntimeError(f"{C['case']}, realization {i+1}: {exc}") from exc
    return tuple(a.astype(np.float32) for a in (h,qx,qy)),(float(y.mean()),float(y.var()),*metrics)


def stage_parallel(folder,c,stage,workers):
    n=c["n"]
    start=state(folder,stage)
    keys=("Y",) if stage=="generate" else ("Head","Qx","Qy")
    if stage=="solve" and state(folder,"generate")!=n:
        raise RuntimeError(f"Generate all fields in {c['case']} first.")
    if start and any(not (folder/(k+".npy")).exists() for k in keys):
        raise RuntimeError(f"Missing array for an existing {stage} checkpoint in {folder}")
    out=[open_array(folder,k,c,create=True) for k in keys]
    if start==n:
        print(f"{c['case']} {stage}: complete",flush=True);return
    labels={i:s for s,ids in c["split_ids"].items() for i in ids}
    records=folder/"FiPy_Diagnostics.csv"
    prior=[]
    if stage=="solve":
        if start:
            with records.open(newline="") as f: prior=list(csv.reader(f))[1:start+1]
            if len(prior)!=start: raise RuntimeError("Solver diagnostics and checkpoint do not match")
        tmp=records.with_suffix(".tmp")
        with tmp.open("w",newline="") as f:
            w=csv.writer(f);w.writerow(RECORD);w.writerows(prior)
        tmp.replace(records)
    fun=generate_one if stage=="generate" else solve_one
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),
                             initializer=init_worker,initargs=(c,stage,folder/"Y.npy")) as pool:
        # Limit queued rows and checkpoint only after array and CSV writes.
        for begin in range(start,n,50):
            end=min(begin+50,n); rows=[]
            for i,res in zip(range(begin,end),pool.map(fun,range(begin,end),chunksize=2)):
                if stage=="generate":out[0][i]=res
                else:
                    arrays,m=res
                    for a,v in zip(out,arrays):a[i]=v
                    rows.append((i+1,i,labels[i+1],c["seeds"][i],*m))
            if rows:
                with records.open("a",newline="") as f:csv.writer(f).writerows(rows)
            flush(folder,stage,end,*out)
            if end%250==0 or end==n: print(f"{c['case']} {stage}: {end}/{n}",flush=True)


def features(y,c):
    # y is a small batch of physical, unstandardized ln K fields.
    y=y.astype(np.float64)
    r=np.exp(-y-np.max(-y,axis=-1,keepdims=True))
    total=r.sum(axis=-1,keepdims=True)
    T=1-(np.cumsum(r,axis=-1)-.5*r)/total
    Tx=-r/(c["dx"]*total)
    Ty=np.zeros_like(y)
    k=np.exp(y)
    yeff=np.log(NX/np.sum(1/k.mean(axis=-2),axis=-1))
    v=np.exp(y-np.max(y,axis=-2,keepdims=True))
    S=(np.cumsum(v,axis=-2)-.5*v)/v.sum(axis=-2,keepdims=True)-(np.arange(NY)+.5)[None,:,None]/NY
    return np.stack((y,np.gradient(y,c["dx"],axis=-1),np.gradient(y,c["dy"],axis=-2),
                     np.broadcast_to(yeff[:,None,None],y.shape),T,Tx,Ty,S),axis=1)


def assemble(folder,c):
    n=c["n"]
    if state(folder,"solve")!=n:raise RuntimeError(f"Solve {c['case']} first.")
    y=open_array(folder,"Y",c)
    start=state(folder,"assemble")
    if start and not (folder/"Inputs.npy").exists():raise RuntimeError("Missing Inputs.npy")
    x=open_array(folder,"Inputs",c,create=True)
    for i in range(start,n,50):
        end=min(n,i+50);v=features(y[i:end],c)
        if not np.isfinite(v).all():raise ValueError("Non-finite input")
        x[i:end]=v;flush(folder,"assemble",end,x)
    print(f"{c['case']} assemble: {n}/{n}",flush=True)


def diagnostics(root,design):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    diag=root/"Diagnostics";diag.mkdir(exist_ok=True)
    single=len(design)==1
    fig,axes=plt.subplots(*( (1,1) if single else (4,3) ),squeeze=False,
                         figsize=(5,4) if single else (12,12),layout="constrained")
    summaries=[]
    for i,c in enumerate(design):
        folder=root/c["case"]
        if state(folder,"generate")!=c["n"]:raise RuntimeError(f"Generate {c['case']} first.")
        yy=open_array(folder,"Y",c)
        # Aggregate raw moments, covariance and per-realization variance.
        lags=np.arange(2*c["cells_per_lambda"]+1)
        cov=np.zeros((2,len(lags)));means=[];variances=[];m2=0.
        for start in range(0,len(yy),32):
            b=yy[start:start+32].astype(float)
            means.extend(b.mean((1,2)));variances.extend(b.var((1,2)))
            m2+=float(np.sum((b*b).mean((1,2))))
            for j,l in enumerate(lags):
                if l==0:cov[:,j]+=np.sum((b*b).mean((1,2)))
                else:
                    cov[0,j]+=np.sum((b[:,:,:-l]*b[:,:,l:]).mean((1,2)))
                    cov[1,j]+=np.sum((b[:,:-l,:]*b[:,l:,:]).mean((1,2)))
        cov/=len(yy);z=lags/c["cells_per_lambda"]
        theory=c["variance"]*np.exp(-np.pi*z*z/4)
        summaries.append((c["case"],len(yy),np.mean(means),m2/len(yy),np.mean(variances),c["variance"]))
        with (diag/(c["case"]+"_covariance.csv")).open("w",newline="") as f:
            w=csv.writer(f);w.writerow(("lag_over_lambda","cov_x","cov_y","theory"));w.writerows(zip(z,*cov,theory))
        plot,ax=plt.subplots(1,3,figsize=(13,3.4),layout="constrained")
        lx,ly=c["domain_in_lambda"]
        ext=(0,lx,0,ly)
        im=ax[0].imshow(yy[0],origin="lower",extent=ext);plot.colorbar(im,ax=ax[0],label="ln K")
        ax[0].set(title="Realization 1",xlabel="x/λ",ylabel="y/λ")
        ax[1].hist(variances,bins=min(30,max(4,len(yy)//2)))
        ax[1].axvline(c["variance"],color="black",ls="--")
        ax[1].set(title="Variance per field",xlabel="Variance")
        for dest in (ax[2],axes.flat[i]):
            dest.plot(z,cov[0],label="x");dest.plot(z,cov[1],label="y")
            dest.plot(z,theory,"k--",label="Target")
            dest.set(title=c["case"],xlabel="Lag / λ",ylabel="Covariance")
            dest.legend(fontsize=8)
        plot.savefig(diag/(c["case"]+".png"),dpi=150);plt.close(plot)
    fig.savefig(diag/("Covariance_inference.png" if single else "Covariance_12_cases.png"),dpi=150);plt.close(fig)
    with (diag/"Ensemble_Summary.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(("case","n","ensemble_mean_Y","second_moment_about_zero",
                                    "mean_within_field_variance","target_variance"));w.writerows(summaries)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("generate","diagnostics","solve","assemble","all"),default="all",
                   help="generate also plots checks; use staged commands to inspect before solving")
    p.add_argument("--output",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--seed",type=int,default=20261118)
    p.add_argument("--correlation-length",type=float,default=2.,
                   help="Numerical integral scale; 2 matches the earlier baseline length convention")
    p.add_argument("--smoke-test",action="store_true",help="8 fields per case, separate default folder")
    p.add_argument("--inference-count",type=int,default=0,
                   help="Prepare only the separate variance-4, r=4 group with this many fields")
    a=p.parse_args()
    if a.workers<1 or a.seed<0 or a.inference_count<0 or not math.isfinite(a.correlation_length) or a.correlation_length<=0:
        p.error("Specify valid workers, seed, inference count and positive correlation length.")
    if a.smoke_test and a.inference_count:
        p.error("--smoke-test and --inference-count are separate runs.")
    name=("Manuscript_Smoke" if a.smoke_test else
          "Manuscript_Inference_Var4" if a.inference_count else "Manuscript_Data")
    root=(a.output or Path(__file__).resolve().parent/name).expanduser().resolve()
    design=configure(a);setup(root,design,a)
    if a.stage in ("generate","all"):
        for c in design:stage_parallel(root/c["case"],c,"generate",a.workers)
    if a.stage in ("generate","diagnostics","all"):diagnostics(root,design)
    if a.stage in ("solve","all"):
        for c in design:stage_parallel(root/c["case"],c,"solve",a.workers)
    if a.stage in ("assemble","all"):
        for c in design:assemble(root/c["case"],c)
    print(f"Finished {a.stage}: {root}",flush=True)


if __name__=="__main__":
    main()
