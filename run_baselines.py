"""Run the original local grid or native initializer + plane ICP on the archived pairs."""
from pathlib import Path
import argparse,os,sys,shutil,json,time,dataclasses,traceback
from replay import base,code,experiment,repo,src,digest
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
os.environ.update(OMP_DYNAMIC='FALSE',PYTHONHASHSEED='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(code/'src'))
sys.dont_write_bytecode=True
sys.path[:0]=[str(experiment),str(code/'src')]
import numpy as np
import common,local_grid
from lidar_study.registration import LocalRegistration,fpfh_registration,learned_registration
from lidar_study.storage import write_json,read_json

def measure(fn):
    t=time.perf_counter()
    try:r=dict(status='ok',result=fn())
    except Exception as exc:
        r=dict(status=getattr(exc,'category','technical_error'),error=str(exc),traceback=traceback.format_exc())
    return dict(r,wall_s=time.perf_counter()-t)

def main():
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=['local','ndt','fpfh','geo'],default='local')
    p.add_argument('--scan',help='Five digit ID. Default all scheduled sites')
    p.add_argument('--all-settings',action='store_true',help='Include the scheduled sensitivity settings')
    p.add_argument('--repository',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--execute',type=Path,help='New output directory. Omit for a read-only plan')
    a=p.parse_args()
    if not (base/"SHA256.json").is_file():p.error("Set LIDAR_ARCHIVE to an extracted core or main directory")
    jobs=[(r['scan'],s) for r in read_json(src/'schedule.json') if a.scan in (None,r['scan']) for s in r['stages'] if s=='primary' or a.all_settings]
    if a.arm=='ndt' and a.all_settings:p.error('Use ndt_extension.py for NDT sensitivities')
    if not jobs:p.error('No scheduled pairs')
    manifest=read_json(base/'SHA256.json')
    for i,s in jobs:
        ps=common.pair_stage(s)
        for f in [src/'labels'/ps/(i+'.json'),src/'inputs'/ps/(i+'.npz')]:
            if digest(f)!=manifest[str(f.relative_to(base))]:raise ValueError(f)
    print(a.arm,len(jobs),'site/settings,',len({(i,common.pair_stage(s)) for i,s in jobs}),'unique pairs')
    if a.execute is None:return
    out=a.execute.resolve()
    if out.is_relative_to(base) or out.is_relative_to(repo):p.error('Choose a new destination outside the package')
    if a.arm=='geo':
        if not a.repository or not a.checkpoint:p.error('Specify a pinned Git checkout and KITTI checkpoint')
        from lidar_study.learned_worker import CHECKPOINT_SHA256
        if digest(a.checkpoint)!=CHECKPOINT_SHA256:p.error('Wrong checkpoint')
    out.mkdir(parents=True,exist_ok=False)
    for name in ['inputs','labels']:shutil.copytree(src/name,out/name)
    for name in ['sites.json','schedule.json']:shutil.copy2(src/name,out/name)
    write_json(out/'invocation.json',dict(argv=sys.argv,jobs=jobs,manifest=digest(base/'SHA256.json')))
    local_grid.ROOT=out
    errors=[]
    for i,s in jobs:
        if a.arm in ('local','ndt'):
            local_grid.run_site((i,s), ['ndt'] if a.arm=='ndt' else local_grid.LOCAL_TYPES)
            row=read_json(out/'local'/s/(i+'.json'))
            if any('failure' in v for m in row['methods'].values() for v in m['rows']):errors.append((i,s))
            continue
        ps=common.pair_stage(s);pair=out/'inputs'/ps/(i+'.npz')
        cfg=common.config(s)
        root=out/'global'/ps/i/a.arm
        desc=root/'descriptor.json'
        with np.load(pair) as z:x,y=z['source'],z['target']
        if not desc.exists():
            if a.arm=='geo':
                cfg.learned.repository=str(a.repository.resolve())
                cfg.learned.checkpoint=str(a.checkpoint.resolve())
                cfg.learned.python=sys.executable
            def coarse():
                result=learned_registration(pair,cfg,20261114,root/'native_worker') if a.arm=='geo' else fpfh_registration(x,y,cfg,20261114)
                return dataclasses.asdict(result)
            d=measure(coarse);d['input_sha256']=digest(pair);write_json(desc,d)
        d=read_json(desc)
        if d['input_sha256']!=digest(pair):raise ValueError('Descriptor input changed')
        def refine():
            align=LocalRegistration(x,y,cfg.local,cfg.voxel_size_m)
            t=d['result']['transform'];r=align.align('plane_icp',np.asarray(t))
            return dict(transform=r.transform,final=dataclasses.asdict(r),prep_s=align.preprocessing_s,coarse=t)
        result=measure(refine) if d['status']=='ok' else dict(d)
        result['descriptor']=str(desc)
        write_json(out/'global'/s/i/a.arm/'decision.json',result)
        print(i,s,result['status'],flush=True)
        if result['status'] not in ('ok','no_solution'):errors.append((i,s))
    write_json(out/'completion.json',dict(jobs=len(jobs),errors=errors))
    if errors:raise SystemExit('Inspect recorded failures')
if __name__=='__main__':main()
