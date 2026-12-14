from common import *
from lidar_study.registration import LocalRegistration,LOCAL_TYPES
from lidar_study.geometry import perturbations,transform_points,fit_metrics,pose_errors
from lidar_study.experiment import reference_flags
from scipy.spatial import cKDTree
from dataclasses import asdict,replace
import time,traceback

def run_site(task, arms=LOCAL_TYPES):
    scan,stage=task;cfg=config(stage)
    output=ROOT/'local'/stage/f'{scan}.json'
    if output.exists(): return
    ps=pair_stage(stage)
    pair=ROOT/'inputs'/ps/f'{scan}.npz'
    meta=read_json(ROOT/'labels'/ps/f'{scan}.json')
    assert file_hash(pair)==meta['sha256']
    G=np.array(meta['G'])
    with np.load(pair) as f: s,t=f['source'],f['target']
    tree=cKDTree(t)
    align=LocalRegistration(s,t,cfg.local,cfg.voxel_size_m)
    geofit=fit_metrics(transform_points(s,G),tree)
    Ds=perturbations(cfg.translation_m,cfg.yaw_deg,cfg.directions,cfg.seed+int(scan))
    methods={}
    pivot=np.eye(4);pivot[:3,3]=G[:3,3]
    for method in arms:
        rows=[]
        ref=align.align(method,G)
        T0=ref.transform
        ref_fit=fit_metrics(transform_points(s,T0),tree)
        relative=np.linalg.inv(G)@T0
        flags=reference_flags(replace(ref,transform=relative),ref_fit,cfg)
        for case in Ds:
            init=pivot@case.matrix@np.linalg.inv(pivot)@G
            entry=dict(id=case.id,translation=case.translation_m,yaw=case.yaw_deg,init=init)
            try:
                zero=not (case.translation_m or case.yaw_deg)
                result=ref if zero else align.align(method,init)
                entry.update(result=asdict(result),error=pose_errors(np.linalg.inv(T0)@result.transform),
                    fit=fit_metrics(transform_points(s,result.transform),tree),reused_zero=zero)
            except Exception:
                entry['failure']=traceback.format_exc()
            rows.append(entry)
        methods[method]=dict(reference=asdict(ref),flags=flags,ref_fit=ref_fit,
            ref_shift=pose_errors(relative),rows=rows)
    write_json(output,dict(scan=scan,stage=stage,input_sha256=meta['sha256'],G=G,
        preprocess_s=align.preprocessing_s,geofit=geofit,methods=methods))
    print(stage,scan,'saved',flush=True)

def jobs():
    sites=read_json(ROOT/'sites.json')['sites']
    return [(r['scan'],stage) for stage in ['primary','gate1.5','gate6','voxel1','cap10k','prior10']
        for r in sites if stage=='primary' or r['rank']%4==1]

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=6) as pool: list(pool.map(run_site,jobs(),chunksize=1))
