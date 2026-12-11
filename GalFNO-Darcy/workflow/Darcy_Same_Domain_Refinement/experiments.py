"""Fixed experiment design and dataset validation for checkpoint 239."""
from pathlib import Path
import csv, json, hashlib
from argparse import Namespace
import numpy as np
from darcy_preparation import make_case, array_shapes, CHANNELS

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
DEFAULT_RUN=BASE/"GalFNO_Darcy_Manuscript_Trainer"/"Runs"/"Joint_20261118_191640"
TRAIN_DATA=BASE/"Manuscript_Data"
ORIGINAL_45=BASE/"GalFNO_Darcy_Manuscript_Inference"/"Inference_Data"
SPEC={
 "A":("var_4_r5",4.,5,(64,128),20261125,21),
 "B":("var_2_r4",2.,4,(128,256),20261125,22),
 "C":("var_2_r4",2.,4,(64,128),None,None),
 "C1":("var_1_r4",1.,4,(64,128),None,None),
}
LABELS={"A":"A_Independent_4_5","B":"B_Larger_Domain_2_4","C":"C_Original_2_4_Test"}
EPOCH,RETRACES=239,2
METRICS=("head_pct","qx_interior_pct","qy_interior_pct")
EXPECTED={f"var_{v}_r{r}":n for v,n in (("0p25",1000),("1",2000),("2",3000),("3",4000)) for r in (2,4,8)}

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
def digest(path):
    with open(path,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def exp_dir(exp,smoke=False):
    return HERE/(LABELS[exp]+("_Smoke" if smoke else ""))
def data_root(exp,smoke=False):
    return TRAIN_DATA if exp=="C" else exp_dir(exp,smoke)/"Data"
def design(exp,smoke=False):
    case,var,r,grid,seed,index=SPEC[exp]
    # Separate, predetermined smoke streams; no smoke members enter either full cohort.
    seed=seed+1 if smoke else seed
    args=Namespace(seed=seed,correlation_length=2.,smoke_test=smoke)
    return make_case(index,var,r,3 if smoke else 100,args,inference=True,grid=grid),args
def csv_rows(path):
    with Path(path).open(newline="") as f:return list(csv.DictReader(f))
def excluded_seeds(training,prior):
    a=csv_rows(Path(training)/"Splits.csv")
    counts={k:0 for k in EXPECTED}; seen=set(); ids=set()
    for row in a:
        case=row["case"]; seed=int(row["gstools_seed"]); id_=int(row["id"])
        if case not in EXPECTED or row["split"] not in ("train","validation","test") or (case,id_) in ids or seed in seen:
            raise ValueError("Original manuscript Splits.csv does not contain distinct original groups, IDs and seeds.")
        counts[case]+=1;seen.add(seed);ids.add((case,id_))
    if counts!=EXPECTED:raise ValueError(f"Expected all 30,000 original fields, found {counts}.")
    b=csv_rows(Path(prior)/"Splits.csv")
    old=[int(row["gstools_seed"]) for row in b if row["case"]=="var_4_r5" and row["split"]=="inference"]
    if len(old)!=100 or len(set(old))!=100:
        raise ValueError("Point --prior-data to the original 100-field 4/5 dataset.")
    if set(old)&seen:raise ValueError("Original 4/5 seeds overlap the training ensemble.")
    return seen|set(old)
def check_new_seeds(training,prior):
    taken=excluded_seeds(training,prior)
    for exp in ("A","B"):
        for smoke in (False,True):
            c,_=design(exp,smoke)
            ss=set(c["seeds"])
            if len(ss)!=c["n"] or ss&taken:
                raise ValueError(f"Seed conflict for {exp}, smoke={smoke}; do not generate until resolved.")
            taken|=ss

def array(folder,key,n,meta):
    a=np.load(Path(folder)/(key+".npy"),mmap_mode="r",allow_pickle=False)
    if a.shape!=(n,*array_shapes(meta["grid_ny_nx"])[key]) or a.dtype!=np.float32:
        raise ValueError(f"Unexpected {key} shape/dtype: {a.shape}, {a.dtype}")
    return a

def setup_case(root,exp,smoke=False):
    case,var,r,grid,_,_=SPEC[exp]
    root=Path(root)
    folder=root/case; m=read(folder/"Dataset_Metadata.json")
    ny,nx=grid; dx=2./r
    split="test" if exp in ("C","C1") else "inference"
    expected=3 if smoke else 100
    if split=="test" and smoke:raise ValueError("The original-grid control is the full archived test split.")
    n=int(m["n"])
    if (m["case"]!=case or m["channel_order"]!=CHANNELS or tuple(m["grid_ny_nx"])!=grid
        or m["variance"]!=var or m["cells_per_lambda"]!=r or
        not np.isclose(m["lambda_integral_scale"],2.) or not np.allclose([m["dx"],m["dy"]],dx)
        or not np.allclose(m["domain"],[nx*dx,ny*dx]) or not np.isclose(m["U"],1/(nx*dx))
        or not np.allclose(m["domain_in_lambda"],[nx/r,ny/r])
        or m.get("head_west")!=1. or m.get("head_east")!=0.):
        raise ValueError(f"Unexpected case metadata in {folder}")
    if split=="test":
        if n!=EXPECTED[case]:raise ValueError(f"Unexpected number of archived fields for {case}.")
    else:
        if n!=expected:raise ValueError("Unexpected number of inference fields.")
        expected_case,_=design(exp,smoke)
        if m["seeds"]!=expected_case["seeds"]:
            raise ValueError("This is not the predetermined independent experiment dataset.")
        for stage in ("generate","solve","assemble"):
            if read(folder/f"{stage}_progress.json")["completed_rows"]!=n:
                raise ValueError(f"Complete {stage} first.")
    rows=sorted((int(row["id"]),int(row["row"]),int(row["gstools_seed"])) for row in csv_rows(root/"Splits.csv")
                if row["case"]==case and row["split"]==split)
    if (len(rows)!=expected or len({z[1] for z in rows})!=expected or len({z[2] for z in rows})!=expected
       or {z[0] for z in rows}!=set(m["split_ids"][split])
       or any(id_!=row+1 or not 0<=row<n or seed!=m["seeds"][row] for id_,row,seed in rows)):
        raise ValueError("Split IDs, rows or seeds do not match the case metadata.")
    for k in ("Inputs","Head","Qx","Qy","Y"):array(folder,k,n,m)
    return folder,m,rows
