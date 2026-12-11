#!/usr/bin/env python3
"""Generate, solve and assemble fresh A or B datasets. No checkpoint needed."""
import argparse
from experiments import TRAIN_DATA, ORIGINAL_45, exp_dir, design, check_new_seeds
from darcy_preparation import setup,stage_parallel,diagnostics,assemble
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment",choices=("A","B"),required=True)
    p.add_argument("--stage",choices=("all","generate","diagnostics","solve","assemble"),default="all")
    p.add_argument("--training-data",type=Path,default=TRAIN_DATA)
    p.add_argument("--prior-data",type=Path,default=ORIGINAL_45)
    p.add_argument("--output",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--smoke-test",action="store_true")
    a=p.parse_args()
    if a.workers<1:p.error("--workers must be positive")
    check_new_seeds(a.training_data,a.prior_data)
    c,opts=design(a.experiment,a.smoke_test)
    root=(a.output or exp_dir(a.experiment,a.smoke_test)/"Data").resolve()
    setup(root,[c],opts); folder=root/c["case"]
    print(f"{a.experiment}: {c['n']} fields, {c['grid_ny_nx']}, domain in lambda {c['domain_in_lambda']}",flush=True)
    if a.stage in ("all","generate"):stage_parallel(folder,c,"generate",a.workers)
    if a.stage in ("all","generate","diagnostics"):diagnostics(root,[c])
    if a.stage in ("all","solve"):stage_parallel(folder,c,"solve",a.workers)
    if a.stage in ("all","assemble"):assemble(folder,c)
    print(f"Finished {a.stage}: {root}",flush=True)
if __name__=="__main__":main()
