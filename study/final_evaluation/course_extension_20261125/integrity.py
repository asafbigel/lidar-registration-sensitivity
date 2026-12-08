"""Independent raw checks, including crop IDs, all solver-input hashes and tier counts."""
from common import *
import hashlib
from scipy.spatial import cKDTree
from lidar_study.data import read_ply
from lidar_study.geometry import transform_points,perturbations
import pandas as pd
from collections import Counter

def main():
    sites=read_json(ROOT/'sites.json')['sites']
    schedule=read_json(ROOT/'schedule.json')
    aerial=read_ply(DATA/'ALIGNED_AERIAL/AERIAL_ALIGNED.ply')
    tree=cKDTree(aerial[:,:2])
    frames=pd.read_csv(ORIG/'outputs/course_pilot_20261031/primary/trajectory.csv',dtype={'scan_id':str}).set_index('scan_id')
    checked=Counter(); native_failures=Counter(); technical=[]
    for row,r in zip(sites,schedule,strict=True):
        scan=r['scan']
        assert scan==row['scan'] and str(scan) not in read_json(ROOT/'sites.json')['known_ids']
        prior=np.round(frames.loc[row['prior_frame'],['x','y']].to_numpy(float)/10)*10
        np.testing.assert_array_equal(prior,row['prior'])
        np.testing.assert_array_equal(np.sort(tree.query_ball_point(prior,80)),np.load(ROOT/'labels/primary'/f'{scan}_als_ids.npy'))
        checked['crop_from_earlier_prior']+=1
        for stage in r['stages']:
            ps=pair_stage(stage)
            p=ROOT/'inputs'/ps/f'{scan}.npz'
            with np.load(p) as f: s,t=f['source'],f['target']
            raw=read_json(ROOT/'local'/stage/f'{scan}.json')
            G=np.array(raw['G']);origin=np.eye(4);origin[:3,3]=G[:3,3]
            cfg=config(stage)
            ds=perturbations(cfg.translation_m,cfg.yaw_deg,3,cfg.seed+int(scan))
            for m,v in raw['methods'].items():
                assert len(v['rows'])==len(ds)
                for c,obs in zip(ds,v['rows'],strict=True):
                    want=origin@c.matrix@np.linalg.inv(origin)@G
                    np.testing.assert_allclose(want,obs['init'],rtol=0,atol=1e-9)
                    if 'failure' in obs: technical.append([scan,stage,m,obs['id'],obs['failure']])
                    checked['controlled_initial_poses']+=1
            for m in ['fpfh','geo','fpfh_plus','geo_plus']:
                path=ROOT/'global'/stage/scan/m/'decision.json';d=read_json(path)
                if d['status']=='technical_error':technical.append([scan,stage,m,d.get('error')])
                if d['status']!='ok':native_failures[(m,d['status'])]+=1
                for branch in ['uniform_weights','permuted_matches','normalized_native','vertical_misalignment_30deg']:
                    if branch in d and d[branch]['status']=='technical_error':technical.append([scan,stage,m,branch,d[branch].get('error')])
                desc=read_json(Path(d['descriptor']))
                if desc['status']=='technical_error':technical.append([scan,stage,m,desc.get('error')])
                assert desc['input_sha256']==file_hash(p)
                checked['paired_method_input_hash']+=1
                if d.get('result',{}).get('candidates') is not None:
                    for c in d['result']['candidates']:
                        if c['status']!='ok': continue
                        arr=np.asarray(c['final']['transform'])
                        assert np.isfinite(arr).all() and abs(np.linalg.det(arr[:3,:3])-1)<1e-4
                        checked['candidate_se3']+=1
                if ps!=stage or desc['status']!='ok': continue
                if m.endswith('plus'):
                    meta=desc['result']
                    assert meta['source_hash']==hashlib.sha256(s.tobytes()).hexdigest()
                    assert meta['target_hash']==hashlib.sha256(t.tobytes()).hexdigest()
                if m.startswith('geo'):
                    pred=desc['result']['prediction'] if m.endswith('plus') else desc['result']['details']
                    assert pred['input_points']==pred['model_points']
                    assert not pred['training'] and pred['reference_correspondences_disabled']
                    checked['zero_shot_exact_input_sizes']+=1
    repeats=read_json(ROOT/'serial_check/repeatability.json')
    assert len(repeats)==32
    receipt=dict(utc=stamp(),checks=checked,technical_failures=technical,
        declared_no_solution=[dict(method=k[0],status=k[1],n=v) for k,v in native_failures.items()],
        serial_rows=len(repeats),serial_same_pose_or_same_no_solution=sum(x['same_pose'] for x in repeats),
        serial_max_matrix_diff=max((x['max_matrix_diff'] or 0) for x in repeats),serial_status_match=all(x.get('same_status',True) for x in repeats))
    write_json(ROOT/'integrity.json',receipt)
    print(receipt)
    if technical:raise RuntimeError('Inspect technical failures')
if __name__=='__main__':main()
