"""Serial repeat of primary scans at frozen ranks 1,9,17,25, with all algorithms."""
from common import *
import os,time,hashlib
import global_runs as arm
from scipy.spatial import cKDTree
from lidar_study.registration import LocalRegistration,LOCAL_TYPES
from lidar_study.geometry import transform_points
from lidar_study.storage import environment
root=ROOT/'serial_check'
if root.exists():
    raise FileExistsError(root)
root.mkdir()
write_json(root/'plan.json',dict(utc=stamp(),ranks=[1,9,17,25],criterion='rank only, fixed stride over the 32 frozen sites',
    purpose='serial timing and state/pose repeatability check; not included in success denominators',same_matrix_atol=1e-4,environment=environment()))
(root/'inputs').symlink_to(ROOT/'inputs',target_is_directory=True)
arm.ROOT=root
rows=[]
for site in read_json(ROOT/'sites.json')['sites'][::8]:
    scan=site['scan']
    source=read_json(ROOT/'local/primary'/f'{scan}.json')
    with np.load(root/'inputs/primary'/f'{scan}.npz') as f: s,t=f['source'],f['target']
    local=LocalRegistration(s,t,config().local,.5)
    for method in LOCAL_TYPES:
        # First nonzero start is saved exactly; all methods see the identical initialization.
        case=next(r for r in source['methods'][method]['rows'] if not r.get('reused_zero',False))
        repeat=local.align(method,np.asarray(case['init']))
        delta=float(np.max(np.abs(repeat.transform-case['result']['transform'])))
        rows.append(dict(scan=scan,method=method,same_pose=delta<1e-4,max_matrix_diff=delta,solver_s=repeat.runtime_s,prep_s=local.preprocessing_s))
    for method in ['fpfh','geo','fpfh_plus','geo_plus']:
        arm.align_global(scan,'primary',method)
        decision_path=Path('global/primary')/scan/method/'decision.json'
        new=read_json(root/decision_path);old=read_json(ROOT/decision_path)
        d=read_json(Path(new['descriptor']))
        def get_pose(doc):
            return doc.get('result',{}).get('transform')
        a=get_pose(new);b=get_pose(old)
        delta=float(np.max(np.abs(np.asarray(a)-b))) if a is not None and b is not None else None
        rows.append(dict(scan=scan,method=method,status=new['status'],same_status=new['status']==old['status'],
            same_pose=(a is None and b is None) if delta is None else delta<1e-4,max_matrix_diff=delta,
            descriptor_s=d['wall_s'],solver_s=new.get('wall_s',0),warm_map_s=d['wall_s']+new.get('wall_s',0)))
    write_json(root/'repeatability.json',rows)
print('rows',len(rows),'same',sum(r['same_pose'] for r in rows))
