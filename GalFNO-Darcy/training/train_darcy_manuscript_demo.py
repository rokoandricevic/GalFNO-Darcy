"""Joint 12-group GalFNO Darcy trainer, including small teaching datasets."""
from datetime import datetime, timedelta
from collections import defaultdict
import argparse, csv, hashlib, json, os, shutil, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing as mp

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import hrvoje_wavelet
import tube_faces

NAMES = ["Y", "dY/dx", "dY/dy", "Yeff", "T", "dT/dx", "dT/dy", "S"]
NX, NY = 128, 64


def batches(index, n):
    for i in range(0, len(index), n):
        yield index[i:i+n]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def decoder(c,k):
    out = nn.Sequential(nn.Conv2d(c,c,k), nn.GELU(), nn.Conv2d(c,1,1))
    nn.init.zeros_(out[-1].weight)
    nn.init.zeros_(out[-1].bias)
    return out


class GalFNO(nn.Module):
    """Shared Fourier-wavelet trunk and our head and staggered face decoders."""
    def __init__(self):
        super().__init__()
        self.lift = nn.Conv2d(7,64,1)
        self.s_weight = nn.Parameter(torch.zeros(64,1,1,1))
        with torch.no_grad():
            self.lift.weight[:,0] *= 3
        self.layers = nn.ModuleList(hrvoje_wavelet.FineSpectral(64) for _ in range(4))
        self.project = nn.Conv2d(64,32,1)
        self.h = decoder(32,1)
        self.fx, self.fy = decoder(32,(1,2)), decoder(32,(2,1))
        self.west, self.east = decoder(32,1), decoder(32,1)
        self.register_buffer("mu",torch.zeros(1,8,1,1))
        self.register_buffer("sd",torch.ones(1,8,1,1))
        x = (torch.arange(NX)+.5)/NX
        self.register_buffer("h0", 1-x)
        self.register_buffer("envelope",4*x*(1-x))

    @torch.no_grad()
    def standardize(self, raw, train, geometry_only=False):
        start = 4 if geometry_only else 0
        stop = 7 if geometry_only else 8
        a = raw[train,start:stop]
        mean = a.mean(axis=(0,2,3),dtype=np.float64)
        std = np.maximum(a.std(axis=(0,2,3),dtype=np.float64),1e-8)
        self.mu[:,start:stop,0,0].copy_(torch.as_tensor(mean,dtype=self.mu.dtype,device=self.mu.device))
        self.sd[:,start:stop,0,0].copy_(torch.as_tensor(std,dtype=self.sd.dtype,device=self.sd.device))

    def forward(self, a):
        a = (a-self.mu)/self.sd
        # Split the lift so all shared weights start exactly as in the baseline.
        z = self.lift(a[:,:7]) + F.conv2d(a[:,7:8], self.s_weight)
        z = z.transpose(-1,-2).contiguous()  # original layer expects [x,y]
        for layer in self.layers:
            z = F.gelu(layer(z))
        z = F.gelu(self.project(z.transpose(-1,-2).contiguous()))
        h = self.h0 + self.envelope*self.h(z)[:,0]
        x = torch.cat((self.west(z[...,:1]),self.fx(z),self.east(z[...,-1:])),dim=-1)[:,0]
        y = self.fy(z)[:,0]
        zero = torch.zeros_like(y[:,:1,:])
        return h, 1+x, torch.cat((zero,y,zero),dim=1)  # q/U


def terms(pred,target,k,dx,dy,u):
    h,x,y = pred
    rh,rx,ry = target
    data = torch.stack(((h-rh).square().mean((1,2)),
                        (x[:,:,1:-1]-rx[:,:,1:-1]).square().mean((1,2)),
                        (y[:,1:-1]-ry[:,1:-1]).square().mean((1,2))),dim=1)
    # Infer the west/east face head from the predicted centre head and face
    # flux, using a half cell. North/south qy is zero by construction.
    hw = h[:,:,0]+(dx/2)*u*x[:,:,0]/k[:,:,0]
    he = h[:,:,-1]-(dx/2)*u*x[:,:,-1]/k[:,:,-1]
    b = ((hw-1).square().mean(1)+he.square().mean(1)
         +(x[:,:,0]-rx[:,:,0]).square().mean(1)+(x[:,:,-1]-rx[:,:,-1]).square().mean(1)
         +y[:,0].square().mean(1)+y[:,-1].square().mean(1))
    net = dy*torch.diff(x,dim=-1)+dx*torch.diff(y,dim=-2)
    return torch.cat((data,b[:,None],net.square().mean((1,2))[:,None]),dim=1)


def relative(pred,target):
    h,x,y = pred
    rh,rx,ry = target
    pairs = ((h,rh),(x[:,:,1:-1],rx[:,:,1:-1]),(y[:,1:-1],ry[:,1:-1]))
    return torch.stack([100*(a-b).flatten(1).norm(dim=1)/b.flatten(1).norm(dim=1).clamp_min(1e-12)
                        for a,b in pairs],dim=1)



SPLITS = ("train", "validation", "test")
EXPECTED = {f"var_{var}_r{r}":n for var,n in
            (("0p25",1000),("1",2000),("2",3000),("3",4000)) for r in (2,4,8)}


class Fields:
    def __init__(self, root, smoke=False):
        self.cases = {}
        by_case = defaultdict(list)
        with (root/"Splits.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                by_case[row["case"]].append((row["split"], int(row["id"]), int(row["row"])))
        if set(by_case) != set(EXPECTED):
            raise ValueError("Expected exactly the 12 manuscript case groups")
        # The preparation script's smoke mode writes 8 fields per group
        # (4/2/2). The original trainer only accepted manuscript-size arrays.
        small = all(len(rows) == 8 for rows in by_case.values())
        if small and not smoke:
            raise ValueError("This is an 8-field-per-group dataset. Run the trainer with --smoke-test.")
        for name,full_count in EXPECTED.items():
            n = 8 if small else full_count
            folder = root/name
            m = json.loads((folder/"Dataset_Metadata.json").read_text())
            rows = by_case[name]
            if (m["case"] != name or m["channel_order"] != NAMES or m["grid_ny_nx"] != [NY,NX]
                    or m["n"] != n or sorted(i for _,_,i in rows) != list(range(n))
                    or any(s not in SPLITS or j != i+1 for s,j,i in rows)):
                raise ValueError(f"Invalid split or geometry metadata: {name}")
            ids = {s:np.array([i for t,_,i in rows if t==s],dtype=int) for s in SPLITS}
            expected_split = (4,2,2) if small else (n-200,100,100)
            if (tuple(map(len,ids.values())) != expected_split
                    or any(set(ids[s]+1)!=set(m["split_ids"][s]) for s in SPLITS)):
                raise ValueError(f"Split mismatch: {name}")
            if smoke:
                ids = {s:ids[s][:v] for s,v in zip(SPLITS,(4,2,2))}
            arrays = {}
            for key,shape in (("Inputs",(8,NY,NX)),("Head",(NY,NX)),
                              ("Qx",(NY,NX+1)),("Qy",(NY+1,NX))):
                a = np.load(folder/f"{key}.npy", mmap_mode="r", allow_pickle=False)
                if a.shape != (n,*shape) or a.dtype != np.float32:
                    raise ValueError(f"Unexpected shape/dtype: {name}/{key}")
                arrays[key] = a
            for stage in ("solve", "assemble"):
                if json.loads((folder/f"{stage}_progress.json").read_text())["completed_rows"] != n:
                    raise ValueError(f"Incomplete {stage} stage in {name}")
            dx,dy,u = (float(m[k]) for k in ("dx","dy","U"))
            r = int(name.rsplit("r",1)[-1])
            if (min(dx,dy,u)<=0 or not np.allclose(m["domain"],[NX*dx,NY*dy])
                    or not np.isclose(u,1/(NX*dx)) or not np.isclose(m["lambda_integral_scale"]/dx,r)
                    or not np.isclose(dx,dy)):
                raise ValueError(f"Inconsistent physical geometry: {name}")
            self.cases[name] = (ids,arrays,(dx,dy,u))
        self.geometry = {}
        self.geometry_epoch = 0

    def raw(self,name,ind):
        x = self.cases[name][1]["Inputs"][ind]
        if name in self.geometry:
            x[:,4:7] = self.geometry[name][ind]
        return x

    def get(self,name,ind,device):
        _,a,(_,_,u) = self.cases[name]
        x = self.raw(name,ind)
        f = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
        return f(x), (f(a["Head"][ind]),f(a["Qx"][ind]/u),f(a["Qy"][ind]/u)), f(np.exp(x[:,0]))

    def batches(self,split,batch,rng=None):
        jobs = [(name,part) for name,(ids,_,_) in self.cases.items()
                for part in batches(rng.permutation(ids[split]) if rng else ids[split],batch)]
        if rng is not None:
            rng.shuffle(jobs)
        return jobs

    def count(self,split):
        return sum(len(c[0][split]) for c in self.cases.values())

    def set_geometry(self,folder,epoch):
        g = {name:np.load(folder/f"Geometry_{epoch:03d}"/f"{name}.npy",mmap_mode="r")
             for name in self.cases} if epoch else {}
        self.geometry = g
        self.geometry_epoch = epoch


@torch.no_grad()
def normalize(net,data, geometry_only=False):
    sl = slice(4,7) if geometry_only else slice(0,8)
    n, sx, s2 = 0, 0, 0
    for name,ind in data.batches("train",32):
        a = data.raw(name,ind)[:,sl].astype(np.float64)
        n += len(ind)*NY*NX
        sx += a.sum(axis=(0,2,3))
        s2 += np.square(a).sum(axis=(0,2,3))
    mu = sx/n
    sd = np.maximum(np.sqrt(np.maximum(s2/n-mu*mu,0)),1e-8)
    net.mu[:,sl,0,0].copy_(torch.as_tensor(mu,dtype=net.mu.dtype,device=net.mu.device))
    net.sd[:,sl,0,0].copy_(torch.as_tensor(sd,dtype=net.sd.dtype,device=net.sd.device))


def trace_job(job):
    dx,dy,y,xq,yq = job
    return tube_faces.worker_on_grid(dx,dy,y,xq,yq)


def atomic_torch(path,payload):
    tmp=path.with_suffix(".tmp")
    torch.save(payload,tmp)
    tmp.replace(path)


def fmt_time(seconds):
    return str(timedelta(seconds=round(seconds)))


def training(args):
    device = torch.device(args.device if args.device != "auto" else
                          "mps" if torch.backends.mps.is_available() else
                          "cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    data = Fields(args.dataset,args.smoke_test)
    batch = args.batch or (2 if args.smoke_test else 10)
    n_data,n_phys,interval = (2,1,1) if args.smoke_test else (200,40,30)
    folder = args.output.expanduser().resolve()
    folder.mkdir(parents=True,exist_ok=False)
    for name in (Path(__file__).name,"hrvoje_wavelet.py","tube_faces.py"):
        shutil.copyfile(Path(__file__).resolve().with_name(name),folder/name)
    shutil.copyfile(args.dataset/"Splits.csv",folder/"Dataset_Splits.csv")
    net = GalFNO().to(device)
    counts = {s:data.count(s) for s in SPLITS}
    write_json(folder/"Run_Config.json",dict(dataset=str(args.dataset.resolve()),device=str(device),
               counts=counts,batch=batch,data_epochs=n_data,physics_epochs=n_phys,refresh_interval=interval,
               mode="smoke" if args.smoke_test else "benchmark" if args.benchmark else "full",
               split_sha256=hashlib.sha256((args.dataset/"Splits.csv").read_bytes()).hexdigest(),
               groups={k:{"dx":v[2][0],"dy":v[2][1],"U":v[2][2],
                          "ids":{s:(ids+1).tolist() for s,ids in v[0].items()}}
                       for k,v in data.cases.items()}))
    print(f"{device}; {counts}; batch {batch}; computing train-only normalization",flush=True)
    normalize(net,data)

    @torch.inference_mode()
    def measure(split):
        net.eval()
        parts,errs,labels = [],[],[]
        for name,ind in data.batches(split,batch):
            a,refs,k = data.get(name,ind,device)
            pred = net(a)
            parts.append(terms(pred,refs,k,*data.cases[name][2]).cpu().numpy())
            errs.append(relative(pred,refs).cpu().numpy())
            labels.extend((name,int(i+1)) for i in ind)
        return np.concatenate(parts),np.concatenate(errs),labels

    @torch.inference_mode()
    def refresh(epoch):
        started=time.monotonic()
        net.eval()
        dest=folder/f"Geometry_{epoch:03d}"
        dest.mkdir()
        n_total=sum(len(ids[s]) for ids,_,_ in data.cases.values() for s in SPLITS)
        processed=0
        change,new_norm=0.,0.
        fractions=defaultdict(list)
        ctx=mp.get_context("spawn")
        pool=ProcessPoolExecutor(max_workers=args.workers,mp_context=ctx) if args.workers>1 else None
        try:
            for name,(ids,a,(dx,dy,_)) in data.cases.items():
                out=np.lib.format.open_memmap(dest/f"{name}.npy",mode="w+",dtype=np.float32,
                                               shape=(len(a["Inputs"]),3,NY,NX))
                for split in SPLITS:
                    for chunk in batches(ids[split],max(batch,4*args.workers)):
                        jobs=[]
                        for ind in batches(chunk,batch):
                            raw=data.raw(name,ind)
                            _,qx,qy=net(torch.from_numpy(raw).to(device))
                            jobs.extend(zip([dx]*len(ind),[dy]*len(ind),raw[:,0],qx.cpu().numpy(),qy.cpu().numpy()))
                        result=list(pool.map(trace_job,jobs,chunksize=1) if pool else map(trace_job,jobs))
                        g=np.stack([r[0] for r in result])
                        if not np.isfinite(g).all():
                            raise RuntimeError("Non-finite retraced channels")
                        out[chunk]=g
                        fractions[split].extend(r[1] for r in result)
                        if split=="train":
                            new=g.astype(float)
                            change+=np.square(new-data.raw(name,chunk)[:,4:7]).sum()
                            new_norm+=np.square(new).sum()
                        processed+=len(chunk)
                        if processed==len(chunk) or processed//250!=(processed-len(chunk))//250:
                            elapsed=time.monotonic()-started
                            print(f"  Retrace {epoch}: {processed}/{n_total}; estimated remaining "
                                  f"{fmt_time(elapsed*(n_total/processed-1))}",flush=True)
                out.flush()
                del out
        finally:
            if pool:
                pool.shutdown()
        data.set_geometry(folder,epoch)
        normalize(net,data,geometry_only=True)
        entry=dict(after_epoch=epoch,seconds=time.monotonic()-started,
                   relative_training_geometry_change=float(np.sqrt(change)/max(np.sqrt(new_norm),1e-8)),
                   complete_fraction={s:float(np.mean(v)) for s,v in fractions.items()})
        print(f"Retrace {epoch} finished in {fmt_time(entry['seconds'])}; training channel change "
              f"{100*entry['relative_training_geometry_change']:.2f}%",flush=True)
        return entry

    print("Measuring initial training losses to set the baseline loss weights",flush=True)
    init=measure("train")[0].mean(0,dtype=np.float64)
    data_weights=np.array([1.,init[0]/max(init[1],1e-12),init[0]/max(init[2],1e-12)])
    weights=np.r_[data_weights,0.,0.]
    history,retraces=[],[]
    best=None
    freeze=False

    def fit(stage,epochs,lr,offset,limit=None):
        nonlocal best,freeze
        opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
        w=torch.tensor(weights,device=device,dtype=torch.float32)
        for ep in range(1,(limit or epochs)+1):
            started=time.monotonic()
            train_sum=0.
            net.train()
            for name,ids in data.batches("train",batch,rng):
                a,refs,k=data.get(name,ids,device)
                opt.zero_grad(set_to_none=True)
                loss=terms(net(a),refs,k,*data.cases[name][2]).mean(0)@w
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"Non-finite training loss in {name}")
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                train_sum+=loss.item()*len(ids)
            sched.step()
            vp,ve,_=measure("validation")
            vp=vp.mean(0,dtype=np.float64)
            h,x,y=np.sqrt(np.mean(ve.astype(float)**2,axis=0))
            score=float(h+x+y)
            overall=offset+ep
            if best is None or score<best["score"]:
                best=dict(score=score,epoch=overall,stage=stage,geometry_epoch=data.geometry_epoch,
                          val_rms=[float(h),float(x),float(y)],weights=weights.tolist())
                atomic_torch(folder/"Model_best.pth",dict(**best,state=net.state_dict()))
            rec=dict(epoch=overall,phase=stage,train_loss=train_sum/counts["train"],
                     validation_loss=float(vp@weights),val_head_pct=h,val_qx_pct=x,val_qy_pct=y,
                     val_boundary_mse=vp[3],val_cell_balance_mse=vp[4],
                     lr=opt.param_groups[0]["lr"],seconds=time.monotonic()-started)
            history.append(rec)
            with (folder/"Training_History.csv").open("a",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(rec))
                if overall==1: writer.writeheader()
                writer.writerow(rec)
            print(f"Epoch {overall:3d} {stage}: {rec['seconds']:.1f}s; loss {rec['train_loss']:.4g}; "
                  f"validation head/qx/qy {h:.2f}/{x:.2f}/{y:.2f}%",flush=True)
            if overall>=3:
                recent=[r["seconds"] for r in history[-3:]]
                remain=n_data+n_phys-overall
                epoch_time=float(np.median(recent))*remain
                pending=0 if freeze or stage=="physics" else sum(
                    j>=ep for j in range(interval,n_data,interval))
                extra=(pending*float(np.median([r["seconds"] for r in retraces]))) if retraces else 0
                stamp=(datetime.now().astimezone()+timedelta(seconds=epoch_time+extra)).strftime("%Y-%m-%d %H:%M %Z")
                note=(f"; includes allowance for up to {pending} retraces" if pending and retraces
                      else "; retraces not yet timed" if pending else "")
                print(f"  Projected full-run epoch finish: {stamp} "
                      f"(~{fmt_time(epoch_time+extra)} remaining{note}; excludes final test)",flush=True)
            if not args.benchmark and stage=="data" and not freeze and ep%interval==0 and ep<epochs:
                retraces.append(refresh(overall))
                write_json(folder/"Retrace_History.json",retraces)
                if len(retraces)>=2 and retraces[-1]["relative_training_geometry_change"]<.05:
                    freeze=True
                    print("Tube inputs settled; stopping refreshes.",flush=True)
                # Only the current and selected geometry can be needed again.
                keep={data.geometry_epoch,best["geometry_epoch"]}
                for old in folder.glob("Geometry_*"):
                    if int(old.name.split("_")[-1]) not in keep:
                        shutil.rmtree(old)

    def restore_best():
        ck=torch.load(folder/"Model_best.pth",map_location=device,weights_only=True)
        net.load_state_dict(ck["state"])
        data.set_geometry(folder,ck["geometry_epoch"])

    fit("data",n_data,.001,0,limit=3 if args.benchmark else None)
    if args.benchmark:
        print("Three-epoch benchmark complete; no retraces or test evaluation. Use a new output folder for full training.",flush=True)
        return
    restore_best()
    p=measure("train")[0].mean(0,dtype=np.float64)
    ldata=float(p[:3]@data_weights)
    weights[3:]=(ldata/max(p[3],1e-8),ldata/max(p[4],1e-12))
    write_json(folder/"Loss_Weights.json",dict(data=data_weights.tolist(),physics=weights.tolist()))
    fit("physics",n_phys,.0001,n_data)
    restore_best()
    parts,ev,labels=measure("test")
    with (folder/"Test_Metrics.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(("case","id","head_pct","qx_interior_pct","qy_interior_pct",
                    "boundary_mse","cell_net_outflow_rms_q_over_u"))
        w.writerows((case,i,*row,p[3],np.sqrt(p[4])) for (case,i),row,p in zip(labels,ev,parts))
    rms=lambda a:np.sqrt(np.mean(a.astype(float)**2,axis=0)).tolist()
    summary=dict(**best,test_rms=rms(ev),metrics=["head","qx_interior","qy_interior"],
                 test_group_rms={name:rms(ev[[case==name for case,_ in labels]]) for name in data.cases})
    write_json(folder/"Summary.json",summary)
    print(f"Selected epoch {best['epoch']}; test RMS head/qx/qy (%): {summary['test_rms']}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    here=Path(__file__).resolve().parent
    p.add_argument("--dataset",type=Path,default=here/"Manuscript_Data")
    p.add_argument("--output",type=Path)
    p.add_argument("--device",choices=("auto","cpu","mps","cuda"),default="auto")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--batch",type=int)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--smoke-test",action="store_true",
                      help="Two data epochs and one physics epoch; accepts the prepared 8-field groups.")
    mode.add_argument("--benchmark",action="store_true")
    a=p.parse_args()
    if not callable(getattr(tube_faces,"worker_on_grid",None)):
        p.error("Use tube_faces.py from the completed joint manuscript run (worker_on_grid is required).")
    if min(a.workers,a.threads,a.batch if a.batch is not None else 1)<1:
        p.error("workers, threads and batch must be positive")
    if not a.output:
        tag="Smoke" if a.smoke_test else "Benchmark" if a.benchmark else "Joint"
        a.output=here/"Runs"/f"{tag}_{datetime.now():%Y%m%d_%H%M%S}"
    warnings.filterwarnings("ignore",message="An output with one or more elements was resized since it had shape.*",
                            category=UserWarning)
    training(a)


if __name__=="__main__":
    main()
