"""Run one scheduled Plus pair in a fresh directory. Default is a read-only plan."""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
from replay import base, src, digest, experiment, repo

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', required=True, choices=['fpfh_plus','geo_plus'])
    p.add_argument('--scan', required=True)
    p.add_argument('--stage', default='primary')
    p.add_argument('--repository', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--execute', type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error('Keep Python assertions enabled')
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
        os.environ[k]='1'
    sys.path.insert(0,str(experiment))
    import global_runs as runs
    import probe
    from lidar_study.learned_worker import CHECKPOINT_SHA256, UPSTREAM_COMMIT
    hashes=json.loads((base/'SHA256.json').read_text())
    def checked(rel):
        path=src/rel
        if digest(path)!=hashes[str(path.relative_to(base))]:
            raise ValueError(f'Archive mismatch in {rel}')
        return path
    schedule=json.loads(checked('schedule.json').read_text())
    if not any(r['scan']==args.scan and args.stage in r['stages'] for r in schedule):
        p.error('Unscheduled scan or stage')
    ps=runs.pair_stage(args.stage)
    pair=checked(f'inputs/{ps}/{args.scan}.npz')
    cfg=runs.config(ps)
    # Gate-only refinement calls pipeline.cfg, which otherwise reads development run.json.
    runs.ext.config=lambda:runs.config(ps)
    if args.arm=='geo_plus':
        if not args.repository or not args.checkpoint:
            p.error('Supply the upstream checkout and KITTI checkpoint')
        revision=subprocess.check_output(['git','-C',args.repository,'rev-parse','HEAD'],text=True).strip()
        if revision!=UPSTREAM_COMMIT or digest(args.checkpoint)!=CHECKPOINT_SHA256:
            p.error('Unexpected upstream revision or weights')
        cfg.learned.repository=str(args.repository.resolve())
        cfg.learned.checkpoint=str(args.checkpoint.resolve())
        cfg.learned.python=sys.executable
        # Redirect the feature worker away from the development run.json.
        # Probe consumes only learned settings and local thread count.
        probe.config=lambda:cfg
        if runs.ext.infer.__globals__ is not vars(probe):
            raise RuntimeError('Unexpected feature worker')
    stages=[ps] if ps==args.stage else [ps,args.stage]
    print(args.arm,args.scan,stages,'input SHA256 verified')
    if args.execute is None:
        return
    out=args.execute.resolve()
    if out.is_relative_to(base) or out.is_relative_to(repo):
        p.error('Use a fresh sibling outside both trees')
    out.mkdir(parents=True,exist_ok=False)
    target=out/pair.relative_to(src)
    target.parent.mkdir(parents=True)
    shutil.copy2(pair,target)
    runs.ROOT=out
    runs.SENS={r['scan'] for r in schedule if len(r['stages'])>1}
    for stage in stages:
        runs.align_global(args.scan,stage,args.arm)
        path=out/'global'/stage/args.scan/args.arm/'decision.json'
        decision=json.loads(path.read_text())
        for key in ['main']+(['normalized_native'] if args.arm=='geo_plus' else []):
            d=decision if key=='main' else decision.get(key,{})
            if d.get('status') not in ('ok','no_solution'):
                raise RuntimeError(f'Inspect {key} in {path}')
            print(stage,key,d['status'],'returned',d.get('result',{}).get('transform') is not None)
if __name__=='__main__':
    main()
