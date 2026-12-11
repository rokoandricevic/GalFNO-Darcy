#!/usr/bin/env python3
"""Verify the original GalFNO model/data, or build a local model archive."""
from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZIP_STORED

CHECKPOINT = '861840151923e6e60d9b996d7b60488c6d57fde6676164f9c497d0952b0e48d6'
SPLITS = '46e9380ad600b6ef4ca73778a7bca2b5331b6dc85003e0ad04907635845bb3d5'
GROUPS = {f'var_{v}_r{r}':n for v,n in (('0p25',1000),('1',2000),('2',3000),('3',4000)) for r in (2,4,8)}
SOURCE = ('train_darcy_manuscript.py','hrvoje_wavelet.py','tube_faces.py')
MODEL = ('Model_best.pth','Summary.json',*SOURCE)
KEYS = ('head_pct','qx_interior_pct','qy_interior_pct')


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def verify_files(root, files):
    for name in files:
        path=root/name
        if not path.is_file() or path.stat().st_size==0:
            raise ValueError(f'Missing or empty: {path}')


def verify_run(run, include_geometry):
    verify_files(run, MODEL)
    if digest(run/'Model_best.pth')!=CHECKPOINT:
        raise ValueError('Model_best.pth does not match the recorded SHA-256 for the manuscript checkpoint.')
    meta=json.loads((run/'Summary.json').read_text())
    if (meta.get('epoch'),meta.get('geometry_epoch'),meta.get('stage'))!=(239,150,'physics'):
        raise ValueError('Summary.json does not describe the published checkpoint.')
    if 'def worker_on_grid(' not in (run/'tube_faces.py').read_text():
        raise ValueError('Supply the original grid-aware tube_faces.py from the completed joint run.')
    required=list(MODEL)
    if include_geometry:
        import numpy as np
        required+=['Test_Metrics.csv','Dataset_Splits.csv',*[f'Geometry_150/{name}.npy' for name in GROUPS]]
        verify_files(run, required)
        if digest(run/'Dataset_Splits.csv')!=SPLITS:
            raise ValueError('The run split archive differs from the original split checksum.')
        with (run/'Test_Metrics.csv').open(newline='') as file:
            rows=list(csv.DictReader(file))
        ref=Path(__file__).resolve().parents[1]/'archive/data/Original_Holdout_Metrics.csv'
        with ref.open(newline='') as file:
            expected={(r['case'],r['id']):[float(r[k]) for k in KEYS] for r in csv.DictReader(file)}
        found={(r['case'],r['id']):[float(r[k]) for k in KEYS] for r in rows}
        if len(rows)!=1200 or set(expected)!=set(found) or not np.allclose(
                [expected[k] for k in expected],[found[k] for k in expected],rtol=2e-6,atol=2e-6):
            raise ValueError('The test metrics do not match the 1,200-field numerical archive.')
        for name,n in GROUPS.items():
            a=np.load(run/'Geometry_150'/f'{name}.npy',mmap_mode='r',allow_pickle=False)
            if a.shape!=(n,3,64,128) or a.dtype!=np.float32:
                raise ValueError(f'Unexpected shape or dtype in Geometry_150/{name}.npy')
    return required


def verify_data(data, full):
    p=data/'Splits.csv'
    if digest(p)!=SPLITS:
        raise ValueError('Training-data Splits.csv differs from the original split checksum.')
    if not full:
        return
    import numpy as np
    shapes={'Y':(64,128),'Inputs':(8,64,128),'Head':(64,128),'Qx':(64,129),'Qy':(65,128)}
    for name,n in GROUPS.items():
        folder=data/name
        verify_files(folder,['Dataset_Metadata.json','generate_progress.json','solve_progress.json',
                             'assemble_progress.json',*[k+'.npy' for k in shapes]])
        for stage in ('generate','solve','assemble'):
            if json.loads((folder/f'{stage}_progress.json').read_text()).get('completed_rows')!=n:
                raise ValueError(f'{name}: incomplete {stage} stage')
        for k,shape in shapes.items():
            a=np.load(folder/(k+'.npy'),mmap_mode='r',allow_pickle=False)
            if a.shape!=(n,*shape) or a.dtype!=np.float32:
                raise ValueError(f'{name}/{k}.npy does not match the manuscript format')


def pack(run, files, out):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent,prefix='galfno-',suffix='.partial',delete=False) as t:
        temp=Path(t.name)
    try:
        # Store large arrays without a second computationally expensive pass.
        with ZipFile(temp,'w',ZIP_STORED,allowZip64=True) as z:
            hashes=[]
            for name in files:
                checksum=digest(run/name)
                hashes.append(f'{checksum}  {name}')
                z.write(run/name,'Model_239/'+name)
            z.writestr('Model_239/SHA256SUMS.txt','\n'.join(hashes)+'\n')
        temp.replace(out)
    finally:
        temp.unlink(missing_ok=True)
    print(f'Created {out}; kept the original run unchanged.')


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--geometry',action='store_true',help='Also verify and include Geometry_150 and the test metrics')
    parser.add_argument('--full-data',action='store_true',help='Check the format of all original prepared arrays')
    parser.add_argument('--pack',type=Path,help='Build a local ZIP; no upload')
    args=parser.parse_args()
    if not (args.data or args.run) or args.pack and not args.run or args.full_data and not args.data:
        parser.error('Supply --run and/or --data; --pack requires --run, --full-data requires --data.')
    try:
        if args.data:
            verify_data(args.data,args.full_data)
            print('Original split checksum verified' + ('; all 12 prepared groups present.' if args.full_data else '.'))
        if args.run:
            files=verify_run(args.run,args.geometry)
            print('Published epoch-239 checkpoint verified' + ('; saved geometry and test metrics present.' if args.geometry else '.'))
            if args.pack:
                pack(args.run,files,args.pack)
    except (OSError,ValueError,KeyError) as err:
        parser.exit(1,f'{err}\n')


if __name__=='__main__':
    main()
