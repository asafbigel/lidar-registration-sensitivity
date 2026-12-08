"""Blind solver. The only per-site input file opened is the two-array NPZ."""
from common import *
import dataclasses,time,traceback
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree
from lidar_study.registration import LocalRegistration,learned_registration,fpfh_registration
from lidar_study.geometry import rigid_transform,transform_points
sys.path.insert(0,str(FINAL))
import pipeline as ext

def measure(call,*args):
    start=time.perf_counter()
    try:
        result=call(*args)
        return dict(status='ok',wall_s=time.perf_counter()-start,result=result)
    except Exception as error:
        return dict(status=getattr(error,'category','technical_error'),error=str(error),
            traceback=traceback.format_exc(),wall_s=time.perf_counter()-start)

def features(scan,stage,kind,root,pair,s,t):
    cfg=config(stage)
    if kind=='geo':
        return dataclasses.asdict(learned_registration(pair,cfg,20261114,root/'native_worker'))
    if kind=='fpfh':
        return dataclasses.asdict(fpfh_registration(s,t,cfg,20261114))
    a,b,w,meta=ext.feature_pack(s,t,root/'features','geo' if kind=='geo_plus' else 'fpfh')
    return meta

def align_global(scan,stage,kind):
    ps=pair_stage(stage)
    root=ROOT/'global'/ps/scan/kind
    path=root/'descriptor.json'
    pair=ROOT/'inputs'/ps/f'{scan}.npz'
    with np.load(pair) as f: s,t=f['source'],f['target']
    if not path.exists():
        root.mkdir(exist_ok=True,parents=True)
        desc=measure(features,scan,ps,kind,root,pair,s,t)
        desc['input_sha256']=file_hash(pair)
        write_json(path,desc)
    desc=read_json(path)
    output=ROOT/'global'/stage/scan/kind/'decision.json'
    if output.exists(): return
    if desc['status']!='ok':
        write_json(output,dict(status=desc['status'],descriptor=str(path),error=desc['error']))
        return
    cfg=config(stage)
    def native(T):
        local=LocalRegistration(s,t,cfg.local,cfg.voxel_size_m)
        result=local.align('plane_icp',np.asarray(T))
        return dict(transform=result.transform,final=dataclasses.asdict(result),prep_s=local.preprocessing_s,coarse=T)
    if kind in {'geo','fpfh'}:
        res=measure(native,desc['result']['transform'])
    else:
        with np.load(root/'features/matches.npz') as f: a,b,w=f['source'],f['target'],f['scores']
        # Same frozen solver and budget across match sources. Voxel map parameter
        # is unused by the point-to-plane refiner. All gates are set explicitly.
        ext.consensus.config=lambda:cfg
        def solve(source,target,a,b,w):
            r=ext.consensus.recover(source,target,a,b,w)
            r['quality']=ext.assess(r['candidates'],source.mean(axis=0))
            r['transform']=r['quality']['transform']
            return r
        if stage.startswith('gate'):
            base=read_json(root/'decision.json')
            gate_name={'gate1.5':'gate_1.5m','gate6':'gate_6m'}[stage]
            res=measure(ext.refine_saved_modes,s,t,base['result'],gate_name) if base.get('result',{}).get('generated_modes') else dict(status='no_solution')
        else:
            res=measure(solve,s,t,a,b,w)
        if kind=='geo_plus':
            res['normalized_native']=measure(native,desc['result']['native_coarse_transform'])
        if stage=='primary' and kind=='geo_plus' and scan in SENS:
            # Remove the usable vertical from the proposal solver only, keeping
            # descriptors, matches, seed and budget fixed. Undo tilt for scoring.
            tilt=np.eye(4)
            from scipy.spatial.transform import Rotation
            tilt[:3,:3]=Rotation.from_euler('x',30,degrees=True).as_matrix()
            ab=measure(solve,transform_points(s,tilt),t,transform_points(a,tilt),b,w)
            if ab.get('result',{}).get('transform') is not None:
                ab['result']['transform']=np.asarray(ab['result']['transform'])@tilt
            res['vertical_misalignment_30deg']=ab
            rng=np.random.default_rng(20261114)
            res['permuted_matches']=measure(solve,s,t,a,b[rng.permutation(len(b))],w)
            res['uniform_weights']=measure(solve,s,t,a,b,np.ones_like(w))
    res['descriptor']=str(path)
    write_json(output,res)
    print(stage,scan,kind,res['status'],flush=True)

def task(args):
    scan,kind,stages=args
    for stage in stages: align_global(scan,stage,kind)

# Execution schedule contains only anonymous scan IDs and stage membership.
SCHEDULE=read_json(ROOT/'schedule.json') if (ROOT/'schedule.json').exists() else []
SENS={row['scan'] for row in SCHEDULE if len(row['stages'])>1}

if __name__=='__main__':
    kinds=['geo','geo_plus'] if sys.argv[1]=='gpu' else ['fpfh','fpfh_plus']
    tasks=[(r['scan'],k,r['stages']) for r in SCHEDULE for k in kinds]
    if sys.argv[1]=='gpu':
        for entry in tasks: task(entry)
    else:
        with ProcessPoolExecutor(max_workers=3) as pool: list(pool.map(task,tasks))
