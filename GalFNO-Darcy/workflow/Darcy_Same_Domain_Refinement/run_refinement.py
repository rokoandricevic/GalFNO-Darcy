#!/usr/bin/env python3
"""Paired Darcy refinement: original 2/4 test C versus 2/8 on the same domain."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing as mp
from pathlib import Path
import tempfile

import darcy_preparation as prep
from experiments import EPOCH, RETRACES, METRICS, DEFAULT_RUN, TRAIN_DATA, setup_case, read, digest
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_C = HERE.parent / "Darcy_Generalization_Experiments" / "C_Original_2_4_Test"
COHORT_SEED = 20261127
RTOL, ATOL = 1e-6, 2e-6
GRID = [128, 256]  # Ny, Nx

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def write_csv(path, columns, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)

def matching_c(training, control, run):
    folder, meta, rows = setup_case(training, "C")
    summary = read(control/"Predictions"/"Final_Summary.json")
    ck_hash = digest(run/"Model_best.pth")
    split_hash = digest(training/"Splits.csv")
    expected = dict(experiment="C", smoke_test=False, case="var_2_r4", n=100,
                    grid_ny_nx=[64,128], domain_in_lambda=[32.0,16.0],
                    checkpoint_sha256=ck_hash, splits_sha256=split_hash, epoch=EPOCH,
                    geometry_epoch=150, retraces=RETRACES, source_split="test")
    if any(summary.get(k) != v for k,v in expected.items()) or not np.allclose(
            [summary[k] for k in ("dx","dy","U")],[meta[k] for k in ("dx","dy","U")]):
        raise ValueError("The archived test C does not match the supplied dataset and checkpoint.")
    path = control/"Predictions"/"Stage_Metrics.csv"
    p = read_csv(path)
    by_stage = {(int(z["id"]),int(z["retraces"])):z for z in p}
    if len(p)!=100*3 or len(by_stage)!=len(p):
        raise ValueError("Expected three unique stage records for each of the 100 C fields.")
    for pred_row,(id_,source_row,seed) in enumerate(rows):
        for stage in range(3):
            z=by_stage[id_,stage]
            if z["case"]!="var_2_r4" or (int(z["source_row"]),int(z["gstools_seed"]),
                                        int(z["prediction_row"]))!=(source_row,seed,pred_row):
                raise ValueError(f"Test C metric row does not match held-out realization {id_}.")
        # Final results in C use the sorted test prediction order above.
    return folder,meta,rows,ck_hash,split_hash,by_stage

def plan(coarse, source_rows, count, smoke, ck_hash, split_hash):
    idx=np.random.default_rng(COHORT_SEED).permutation(len(source_rows))[:count]
    if smoke:
        idx=idx[:2]  # same preselected cohort; separate trial output
    selected=[source_rows[i] for i in idx]
    fine={**coarse, "case":f"var_{coarse['variance']:g}_r8", "cells_per_lambda":8, "grid_ny_nx":GRID,
          "dx":coarse["dx"]/2, "dy":coarse["dy"]/2, "n":len(selected),
          "seeds":[x[2] for x in selected],
          "split_ids":{"inference":list(range(1,len(selected)+1))}}
    span=np.array(GRID[::-1])*[fine["dx"],fine["dy"]]
    if not np.allclose(span,coarse["domain"]):
        raise ValueError("Fine and coarse domains differ.")
    manifest=dict(experiment="D", design="paired same-domain refinement", smoke_test=smoke,
                  selection_seed=COHORT_SEED, pilot_size=count,
                  checkpoint_sha256=ck_hash, coarse_splits_sha256=split_hash,
                  coarse_grid_ny_nx=coarse["grid_ny_nx"], fine_grid_ny_nx=GRID,
                  domain_in_lambda=coarse["domain_in_lambda"], U=coarse["U"],
                  pairs=[[fine_row,id_,coarse_row,seed]
                         for fine_row,(id_,coarse_row,seed) in enumerate(selected)])
    return fine,selected,manifest

def init_fields(path, coarse, fine):
    global ARCHIVED,SRF,COARSE_XY,FINE_XY
    import gstools as gs
    ARCHIVED=np.load(path,mmap_mode="r",allow_pickle=False)
    # Match the archived generation script (including SRF mean and mode count).
    cov=gs.Gaussian(dim=2,var=coarse["variance"],integral_scale=coarse["lambda_integral_scale"],nugget=0.)
    SRF=gs.SRF(cov,mean=0.,generator="RandMeth",mode_no=2000)
    def xy(m):
        ny,nx=m["grid_ny_nx"]
        return ((np.arange(nx)+.5)*m["dx"],(np.arange(ny)+.5)*m["dy"])
    COARSE_XY,FINE_XY=xy(coarse),xy(fine)

def field_pair(row):
    id_,source_row,seed=row
    archived=ARCHIVED[source_row]
    y=np.asarray(SRF.structured(COARSE_XY,seed=seed).T,dtype=np.float32)
    maxerr=float(np.max(abs(y-archived)))
    if not np.allclose(y,archived,rtol=RTOL,atol=ATOL):
        raise ValueError(f"Cannot reproduce archived coarse lnK for ID {id_}, seed {seed}; "
                         f"max |difference|={maxerr:.6g}. Use the original GSTools environment.")
    fine=np.asarray(SRF.structured(FINE_XY,seed=seed).T,dtype=np.float32)
    if fine.shape!=tuple(GRID) or not np.isfinite(fine).all():
        raise ValueError(f"Invalid fine lnK for ID {id_}.")
    return fine,(maxerr,float(archived.mean()),float(archived.var()),float(fine.mean()),float(fine.var()))

def verify_fine(folder, fine, manifest):
    proof=read(folder/"Pairing_Verification.json")
    if (proof["manifest_sha256"]!=digest(folder.parent/"Manifest.json") or
        proof["n"]!=fine["n"] or proof["fine_Y_sha256"]!=digest(folder/"Y.npy") or
        proof["pairing_csv_sha256"]!=digest(folder/"Pairing.csv") or
        read(folder/"Dataset_Metadata.json")!=fine or
        read(folder.parent/"Manifest.json")!=manifest):
        raise ValueError("Fine dataset, seed pairs, or verification report no longer match.")

def prepare(folder, source_folder, coarse, fine, selected, manifest, workers):
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"Dataset_Metadata.json"
    if path.exists() and read(path)!=fine:
        raise ValueError("The fine dataset already has different metadata. Use a new --output.")
    prep.write_json(path,fine)
    n=len(selected)
    if prep.state(folder,"generate")==n:
        verify_fine(folder,fine,manifest)
    else:
        import gstools as gs
        print(f"Verifying archived coarse fields and sampling paired fine fields (GSTools {gs.__version__}).",flush=True)
        if workers==1:
            init_fields(source_folder/"Y.npy",coarse,fine)
            fields=list(map(field_pair,selected))
        else:
            with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),
                                     initializer=init_fields,
                                     initargs=(source_folder/"Y.npy",coarse,fine)) as pool:
                fields=list(pool.map(field_pair,selected))
        out=prep.open_array(folder,"Y",fine,create=True)
        out[:]=np.stack([x[0] for x in fields])
        out.flush()
        write_csv(folder/"Pairing.csv",("fine_row","test_C_id","coarse_row","gstools_seed",
            "max_abs_coarse_lnK_reproduction_error","coarse_mean_lnK","coarse_var_lnK",
            "fine_mean_lnK","fine_var_lnK"),
            ((*r,*f[1]) for r,f in zip(manifest["pairs"],fields)))
        prep.write_json(folder/"Pairing_Verification.json",dict(n=n,gstools_version=gs.__version__,
            atol=ATOL,rtol=RTOL,max_abs_coarse_reproduction_error=max(x[1][0] for x in fields),
            manifest_sha256=digest(folder.parent/"Manifest.json"),fine_Y_sha256=digest(folder/"Y.npy"),
            pairing_csv_sha256=digest(folder/"Pairing.csv")))
        prep.flush(folder,"generate",n,out)
    print(f"Coarse-field pairing verified for all {n} realizations.",flush=True)
    prep.stage_parallel(folder,fine,"solve",workers)
    prep.assemble(folder,fine)

def infer(run,folder,fine,selected,output,workers,batch,device_arg,*,label="D"):
    from run_experiment import load_model,predict,score
    import torch
    torch.set_num_threads(4)
    if any(prep.state(folder,k)!=fine["n"] for k in ("generate","solve","assemble")):
        raise ValueError("Prepare the fine dataset before prediction.")
    if (output/"Final_Summary.json").is_file():
        print("Reusing completed fine-grid predictions.",flush=True)
        return
    if output.exists():
        raise ValueError("Predictions exists without a completion report. Use a fresh output folder.")
    device=torch.device(device_arg if device_arg!="auto" else "mps" if torch.backends.mps.is_available()
                        else "cuda" if torch.cuda.is_available() else "cpu")
    # Use the exact large-grid adaptation tested in B without changing
    # the experiment's physical metadata or the model's learned weights.
    trainer,net,checkpoint,note=load_model(run,torch,"B",device)
    fine_rows=[(i,j,seed) for j,(i,_,seed) in enumerate(selected)]
    print(f"{label}: {fine['grid_ny_nx']} on the original domain, checkpoint {EPOCH}, "
          f"{RETRACES} retraces, {device}",flush=True)
    with tempfile.TemporaryDirectory(prefix="predicting-",dir=output.parent) as scratch:
        d=Path(scratch)/"Predictions"
        d.mkdir()
        p,frac,timing=predict(trainer,net,torch,device,folder,fine,fine_rows,d,batch,workers)
        metrics=score(trainer,torch,folder,fine,fine_rows,p,frac,d,batch)
        prep.write_json(d/"Final_Summary.json",dict(experiment="D",n=fine["n"],
            epoch=EPOCH,retraces=RETRACES,checkpoint_sha256=digest(checkpoint),
            manifest_sha256=digest(folder.parent/"Manifest.json"),case=fine["case"],
            grid_ny_nx=GRID,domain_in_lambda=fine["domain_in_lambda"],
            dx=fine["dx"],dy=fine["dy"],U=fine["U"],device=str(device),
            batch=batch,workers=workers,adaptation=note,timing=timing,**metrics))
        d.rename(output)

def main(argv=None, *, experiment_b=False):
    description=("Manuscript Experiment B: paired 2/4 → 2/8 grid refinement on a fixed physical domain."
                 if experiment_b else __doc__)
    p=argparse.ArgumentParser(description=description)
    p.add_argument("--training-data",type=Path,default=TRAIN_DATA)
    p.add_argument("--control",type=Path,default=DEFAULT_C,help="Test C directory containing Predictions and Figures.")
    p.add_argument("--run",type=Path,default=DEFAULT_RUN)
    p.add_argument("--output",type=Path)
    p.add_argument("--count",type=int,default=20,help="Number of held-out C realizations to select; default 20.")
    p.add_argument("--smoke-test",action="store_true",help="Use the first two pairs in a separate output folder.")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--batch",type=int,default=1)
    p.add_argument("--device",choices=("auto","cpu","mps","cuda"),default="auto")
    p.add_argument("--stage",choices=("all","prepare","predict","compare"),default="all")
    p.add_argument("--no-btc",action="store_true",help="Compare field errors only; use --stage compare later for transport.")
    if experiment_b:
        p.add_argument("--streamlines",action="store_true",help="Also trace matched paths from the saved discharges.")
    a=p.parse_args(argv)
    if not 2<=a.count<=100 or min(a.workers,a.batch)<1:
        p.error("Require 2–100 pairs and positive workers and batch size.")
    streamlines=getattr(a,"streamlines",False)
    if streamlines and a.stage not in ("all","compare"):
        p.error("--streamlines requires --stage all or --stage compare.")
    training,control,run=(x.resolve() for x in (a.training_data,a.control,a.run))
    out=(a.output or HERE/(f"Smoke_2_from_{a.count}" if a.smoke_test else f"Pilot_{a.count}")).resolve()
    if any(out==d or d in out.parents or out in d.parents for d in (training,control,run)):
        p.error("The new output must be separate from the archive folders.")
    coarse_folder,coarse,source_rows,ck_hash,split_hash,c_metrics=matching_c(training,control,run)
    fine,selected,manifest=plan(coarse,source_rows,a.count,a.smoke_test,ck_hash,split_hash)
    if experiment_b:
        print("Experiment B: variance 2, 4 → 8 cells per correlation length, "
              "fixed 32λ × 16λ domain (x × y).",flush=True)
    f=out/"Manifest.json"
    if not f.is_file():
        if a.stage not in ("all","prepare"):
            p.error("No paired dataset found. Run --stage prepare or --stage all first.")
        if out.exists() and any(out.iterdir()):
            p.error("Output already contains other files. Choose a new folder.")
        out.mkdir(parents=True,exist_ok=True)
        prep.write_json(f,manifest)
    elif read(f)!=manifest:
        p.error("Output manifest differs from the requested cohort or archive. Use a new folder.")
    folder=out/"Data"
    if a.stage in ("prepare","all"):
        prepare(folder,coarse_folder,coarse,fine,selected,manifest,a.workers)
    if a.stage in ("predict","all","compare"):
        verify_fine(folder,fine,manifest)
    if a.stage in ("predict","all"):
        infer(run,folder,fine,selected,out/"Predictions",a.workers,a.batch,a.device,
              label="B" if experiment_b else "D")
    if a.stage in ("compare","all"):
        from compare_refinement import compare
        compare(out,folder,fine,selected,control,coarse_folder,coarse,c_metrics,manifest,a.no_btc)
        if streamlines:
            from plot_matched_streamlines import main as plot_streamlines
            plot_streamlines([str(out),"--training-data",str(training),
                              "--control",str(control),"--run",str(run)])
        if experiment_b:
            summary=read(out/"Refinement_Summary.json")
            prep.write_json(out/"Experiment_B_Summary.json",dict(
                experiment="B", design="paired mesh refinement at fixed domain",
                variance_lnK=2, domain_in_lambda_xy=manifest["domain_in_lambda"],
                original_case=coarse["case"], refined_case=fine["case"],
                original_grid_ny_nx=coarse["grid_ny_nx"], refined_grid_ny_nx=fine["grid_ny_nx"],
                original_cells_per_lambda=4, refined_cells_per_lambda=8,
                checkpoint_epoch=EPOCH, checkpoint_sha256=ck_hash, prediction_retraces=RETRACES,
                paired_test_C_ids=[i for i,_,_ in selected], **summary))
    print(f"Output: {out}",flush=True)

if __name__=="__main__":
    main()
