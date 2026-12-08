from pathlib import Path
import sys,json,time
import numpy as np
from stable_geo import generate,canonicalize,config,C
from lidar_study.geometry import rigid_transform,transform_points,pose_errors
from lidar_study.storage import write_json,file_hash
O=Path(__file__).resolve().parent;B=C/'outputs/study_20_locations_20261102/primary'
def read(p):return json.loads(p.read_text())
def err(S,D,T):
 r=pose_errors(np.linalg.inv(T)@S@D);r['success_full_rotation']=bool(r['translation_error_m']<1 and r['rotation_error_deg']<5);return r

def main():
 stage=sys.argv[1] if len(sys.argv)>1 else 'discovery'
 poses={'discovery':[(20,0,0,45)],'pose_check':[(11.3,-7.1,1.2,37),(-13.7,17.9,-.8,-73)]}[stage]
 plan={'stage':stage,'sites':['location_000','location_001','location_002'],'poses_translation_xyz_yaw':poses,'scales':[.5] if stage=='pose_check' else [.5,.25],'source_canonical_heading_deg':list(range(0,360,45)) if stage=='pose_check' else [0,90,180,270],'candidate_count_per_pair':8,'selection':'minimum all-source capped MSE 3m after plane ICP, no T0 or D access','target':'original aerial-only 80m crop, original fixed points and cap; no stronger crop prior','refiner':'unchanged 50 iterations, 3m gate','reference':'original fixed plane ICP T0; evaluation only','limits':'3 development sites, known vertical/yaw perturbations; no heldout or unrestricted city localization','training':False,'source_hashes':{str(p):file_hash(p) for p in (C/'src/lidar_study').glob('*.py')},'wrapper_sha256':file_hash(O/'stable_geo.py')}
 out=O/stage;out.mkdir(exist_ok=False);write_json(out/'plan.json',plan);rows=[];invariance=[]
 for loc in plan['sites']:
  with np.load(B/'pairs'/f'{loc}.npz') as f:src,tgt=f['source'],f['target']
  T0=np.array(read(B/'records'/loc/'plane_icp__reference.json')['transform']);seed=read(B/'records'/loc/'geotransformer__fixed_pair.json')['coarse_result']['details']['seed'];canon,A,stats=canonicalize(src,True)
  for i,(x,y,z,yaw) in enumerate(poses):
   D=rigid_transform((x,y,z),yaw);ss=transform_points(src,D);cc,AA,_=canonicalize(ss,True)
   maxdiff=float(np.max(np.abs(cc-canon)));invariance.append(dict(location=loc,pose=i,max_canonical_coordinate_difference=maxdiff,max_transform_difference=float(np.max(np.abs(AA@D-A)))))
   assert maxdiff<1e-8
   result=generate(ss,tgt,out/f'{loc}_pose{i}',seed,scales=tuple(plan['scales']),headings=tuple(plan['source_canonical_heading_deg']))
   # Evaluation is downstream of the complete label-free selection.
   row={'location':loc,'pose_index':i,'D':D,'T0':T0,'status':result['status'],'selected_candidate':result['selected_candidate'],'wall_s':result['total_wall_s'],'candidates':[]}
   for r in result['candidates']:
    v={'candidate':r['candidate'],'status':r['status'],'selected':r['candidate']==result['selected_candidate'],'geometry_score':r.get('final_geometry',{}).get('capped_mse_3m')}
    if r['status']=='ok':v.update(coarse_errors=err(r['coarse_transform'],D,T0),final_errors=err(r['final']['transform'],D,T0))
    else:v.update(error=r.get('error'),failure_category=r.get('failure_category'))
    row['candidates'].append(v)
   if result['status']=='ok':row['selected_errors']=err(result['transform'],D,T0);row['effective_transform']=np.array(result['transform'])@D
   row['any_candidate_success']=any(r.get('final_errors',{}).get('success_full_rotation',False) for r in row['candidates'])
   rows.append(row);write_json(out/'evaluation.json',rows);write_json(out/'canonical_invariance.json',invariance)
   print('SELECTED',loc,i,row['selected_candidate'],row.get('selected_errors'), 'ANY',row['any_candidate_success'],flush=True)
 assert all(file_hash(Path(p))==h for p,h in plan['source_hashes'].items())
 write_json(out/'completion.json',dict(state='complete',pairs=len(rows),candidate_runs=8*len(rows),selected_successes=sum(r.get('selected_errors',{}).get('success_full_rotation',False) for r in rows),pairs_with_successful_candidate=sum(r['any_candidate_success'] for r in rows),source_code_unchanged=True))
if __name__=='__main__':main()
