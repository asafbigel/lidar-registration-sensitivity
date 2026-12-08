"""Select exact scan IDs from metadata only, excluding known paired and development uses."""
from common import *
import csv,re
from scipy.spatial import cKDTree

def named_ids(doc):
    found=set()
    if isinstance(doc,dict):
        for k,v in doc.items():
            if k in {'scan','scan_id','middle_scan_id','scan_ids','id','old_ids'}:
                for val in v if isinstance(v,list) else [v]:
                    if isinstance(val,str) and re.fullmatch(r'(tum-)?\d{5}',val):
                        found.add(val[-5:])
            if isinstance(v,(dict,list)):
                found.update(named_ids(v))
    elif isinstance(doc,list):
        for item in doc: found.update(named_ids(item))
    return found

def freeze():
    assert not (ROOT/'sites.json').exists()
    tr=ORIG/'outputs/course_pilot_20261031/primary/trajectory.csv'
    rows=list(csv.DictReader(tr.open()))
    ids=np.array([r['scan_id'] for r in rows]); xy=np.array([[float(r[k]) for k in ('x','y')] for r in rows])
    survey=PF/'surveys/all-scans-20261102/plan.json'
    splits={r['id']:r['split'] for r in read_json(survey)['scans']}
    old=read_json(PREVIOUS/'locations.json')['locations']
    logs={}
    paths=set((ORIG/'outputs').rglob('pairs.json')) | set((ORIG/'outputs').rglob('preparation.json'))
    paths.update((STUDY/'outputs').rglob('locations.json'))
    paths.update((STUDY/'analysis').glob('*/**/design.json'))
    paths.update((STUDY/'analysis').glob('*/**/selection.json'))
    paths.update((PF/'grid-explorer/runs').glob('*/config.json'))
    paths.update((PF/'experiments').glob('*/config.json'))
    for p in sorted(paths):
        available=named_ids(read_json(p)).intersection(ids)
        if available: logs[str(p)]=sorted(available)
    known=set().union(*logs.values())
    # Additional single-site results with the city embedded in the directory name.
    for p in (STUDY/'analysis').glob('**/tum-[0-9][0-9][0-9][0-9][0-9]'):
        if p.is_dir(): known.add(p.name[-5:])
    mask=np.isin(ids,list(known))
    d=cKDTree(xy[mask]).query(xy)[0]
    eligible=(~mask)&np.array([splits[i] in {'test','embargo'} for i in ids])&(np.arange(len(ids))>=50)
    selected=[]
    for rank in range(32):
        k=int(np.argmax(np.where(eligible,d,-np.inf)))
        assert eligible[k]
        # Prior from the trajectory 50 frames earlier, quantized on a 10 m map grid.
        prior=(np.round(xy[k-50]/10)*10).tolist()
        selected.append(dict(scan=ids[k],rank=rank+1,xy=xy[k],split=splits[ids[k]],prior=prior,
            prior_frame=ids[k-50],nearest_known_or_preceding_m=float(d[k]),
            raw_sha256=[file_hash(pcd(ids[k],s)) for s in (1,2)]))
        eligible[k]=False
        d=np.minimum(d,np.linalg.norm(xy-xy[k],axis=1))
    # Fixed mounting up from PRIOR sites, expressed in scanner-1's own axes.
    normals=[viewpoint(pcd(r['scan_id'],1))[:3,:3].T@[0,0,1] for r in old]
    up=np.median(normals,axis=0);up/=np.linalg.norm(up)
    L=Rotation.align_vectors([[0.,0.,1.]],[up])[0].as_matrix()
    oldxy=np.array([r['origin'][:2] for r in old])
    out=dict(created=stamp(),sites=selected,source_hash=file_hash(tr),split_hash=file_hash(survey),
        up_calibration_ids=[r['scan_id'] for r in old],sensor_to_level=L,known_ids=sorted(known),
        exclusions=logs,all_scan_survey_sensor1=len(splits),
        max_distance_from_old20=float(cKDTree(oldxy).query(xy)[0].max()),
        scope='New paired registration tests within Munich; all scanner-1 inputs previously scored. Metadata exclusion inventory is not exhaustive.')
    write_json(ROOT/'sites.json',out)
    print(len(known),[(r['scan'],round(r['nearest_known_or_preceding_m'],1)) for r in selected])
if __name__=='__main__': freeze()
