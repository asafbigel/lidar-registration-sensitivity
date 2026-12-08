"""Bounded development diagnostics. Original inputs/code/results stay immutable."""
from pathlib import Path
import sys,json,hashlib,time,traceback,csv,copy,dataclasses
import numpy as np
from scipy.spatial import cKDTree
O=Path(__file__).resolve().parent;C=O.parents[1];B=C/'outputs/study_20_locations_20261102/primary';sys.path.insert(0,str(C/'src'))
from lidar_study.config import Config,LocalConfig,ReferenceConfig,FPFHConfig,LearnedConfig
from lidar_study.registration import fpfh_registration,learned_registration,LocalRegistration
from lidar_study.geometry import rigid_transform,transform_points,pose_errors
from lidar_study.storage import write_json,file_hash

def read(p):return json.loads(p.read_text())
def config():
 d=copy.deepcopy(read(B/'run.json')['config'])
 for k,cls in [('local',LocalConfig),('reference',ReferenceConfig),('fpfh',FPFHConfig),('learned',LearnedConfig)]:d[k]=cls(**d[k])
 d['learned'].timeout_s=180
 return Config(**d).validate()

def evaluate(S,D,T0):return pose_errors(np.linalg.inv(T0)@S@D)

def main():
 out=O/'runs';out.mkdir(exist_ok=False)
 # Freeze before running: three previously inspected development cases, no result-based replacements.
 plan={'sites':['location_000','location_001','location_002'],'variants':{'baseline':{'translation_m':0,'yaw_deg':0},'shift20':{'translation_m':20,'yaw_deg':0},'shift20_yaw45':{'translation_m':20,'yaw_deg':45},'fpfh_radius3_6':{'normal_radius_m':3,'feature_radius_m':6,'all_other_parameters':'same'},'geo_scale_half':{'scale':0.5,'both_clouds_scaled':True,'output_translation_divided_by_scale':True,'refiner_original_metric_units':True}},'global_jobs':26,'local_baseline_jobs':6,'scope':'Diagnostic development cases; not held-out, not a success-rate estimate','truth_policy':'Real cases evaluated against fixed original plane-ICP T0; synthetic same-cloud case uses exact known transform','no_label_input':'Only source/target arrays and constant configuration enter each global method; T0/D used only to construct diagnostic input and evaluate','source_hashes':{str(p):file_hash(p) for p in (C/'src/lidar_study').glob('*.py')}}
 write_json(O/'plan.json',plan)
 density=[];saved=[]
 for loc in [f'location_{i:03}' for i in range(20)]:
  with np.load(B/'pairs'/f'{loc}.npz') as a:src,tgt=a['source'],a['target']
  T0=np.array(read(B/'records'/loc/'plane_icp__reference.json')['transform']);ss=transform_points(src,T0)
  for name,pts,other in [('source',ss,tgt),('target',tgt,ss)]:
   tree=cKDTree(pts);nn=tree.query(pts,k=2,workers=1)[0][:,1];dist=cKDTree(other).query(pts,workers=1)[0]
   for rad in [1.,1.275,2.5,3.,6.]:
    count=tree.query_ball_point(pts,rad,return_length=True,workers=1)
    density.append(dict(location=loc,cloud=name,points=len(pts),radius_m=rad,mean_neighbors_including_self=float(np.mean(count)),fraction_under3_neighbors=float(np.mean(count<3)),fraction_only_self=float(np.mean(count<=1)),median_nn_m=float(np.median(nn)),overlap1m_under_plane_T0=float(np.mean(dist<1)),overlap2m_under_plane_T0=float(np.mean(dist<2))))
  for method in ['fpfh','geotransformer']:
   r=read(B/'records'/loc/f'{method}__fixed_pair.json');saved.append(dict(location=loc,method=method,status=r['status'],eligible=r['reference_reliable'],initial_error_m=pose_errors(np.linalg.inv(T0))['translation_error_m'],initial_success=pose_errors(np.linalg.inv(T0))['success_1m_5deg'],coarse_error_m=r.get('coarse_reference_errors',{}).get('translation_error_m'),coarse_rotation_deg=r.get('coarse_reference_errors',{}).get('rotation_error_deg'),final_error_m=r.get('translation_error_m'),final_success=r.get('success_1m_5deg',False)))
 for name,rows in [('density.csv',density),('saved_global_baseline.csv',saved)]:
  with (O/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print('density and saved-result audit complete',flush=True)
 records=[]
 for loc in plan['sites']:
  with np.load(B/'pairs'/f'{loc}.npz') as a:src,tgt=a['source'],a['target']
  T0=np.array(read(B/'records'/loc/'plane_icp__reference.json')['transform']);seed=read(B/'records'/loc/'geotransformer__fixed_pair.json')['coarse_result']['details']['seed']
  for variant in ['baseline','shift20','shift20_yaw45','fpfh_radius3_6','geo_scale_half']:
   D=rigid_transform((20,0,0) if variant.startswith('shift20') else (0,0,0),45 if variant=='shift20_yaw45' else 0);ss=transform_points(src,D)
   methods=['fpfh'] if variant.startswith('fpfh_') else ['geotransformer'] if variant=='geo_scale_half' else ['fpfh','geotransformer']
   for method in methods:
    records.append(run_one(out,loc,variant,method,ss,tgt,D,T0,seed));write_json(O/'records.json',records)
   if variant.startswith('shift20'):
    directory=out/loc/variant/'local_identity';directory.mkdir(parents=True);start=time.perf_counter()
    try:
     result=LocalRegistration(ss,tgt,config().local,0.5).align('plane_icp',np.eye(4));r=dict(location=loc,variant=variant,method='plane_icp_from_identity',status='ok',final=dataclasses.asdict(result),final_errors=evaluate(result.transform,D,T0),reference='fixed original plane ICP T0')
    except Exception as e:r=dict(location=loc,variant=variant,method='plane_icp_from_identity',status='failed',error=str(e),traceback=traceback.format_exc())
    r['wall_s']=time.perf_counter()-start;write_json(directory/'result.json',r);records.append(r);write_json(O/'records.json',records)
 # Same-sensor known-transform sanity control, not a cross-domain performance result.
 with np.load(B/'pairs/location_001.npz') as a:s=a['source']
 s=s[np.sort(np.random.default_rng(20261111).choice(len(s),6000,replace=False))];D=rigid_transform((20,0,0),45)
 for method in ['fpfh','geotransformer']:
  records.append(run_one(out,'synthetic_same_MLS','shift20_yaw45',method,transform_points(s,D),s,D,np.eye(4),20261111));write_json(O/'records.json',records)
 assert len(records)==32
 assert all(file_hash(Path(p))==sha for p,sha in plan['source_hashes'].items())
 write_json(O/'completion.json',dict(state='complete',records=len(records),global_jobs=26,local_control_jobs=6,source_unchanged=True,failures=sum(r['status']!='ok' for r in records),training=False))
 print('COMPLETE',len(records),flush=True)

def run_one(root,loc,variant,method,source,target,D,T0,seed):
 directory=root/loc/variant/method;directory.mkdir(parents=True);cfg=config();scale=.5 if variant=='geo_scale_half' else 1.
 if variant=='fpfh_radius3_6':cfg.fpfh.normal_radius_factor=6.;cfg.fpfh.feature_radius_factor=12.
 pair=directory/'input.npz';np.savez_compressed(pair,source=source*scale,target=target*scale)
 row=dict(location=loc,variant=variant,method=method,seed=int(seed),input_file=str(pair),input_sha256=file_hash(pair),original_pair_sha256=file_hash(B/'pairs'/f'{loc}.npz') if loc.startswith('location_') else None,D=D,scale=scale,reference_transform=T0,reference='known exact transform' if loc.startswith('synthetic') else 'fixed original plane ICP T0',config=cfg.as_dict(),initial_errors=evaluate(np.eye(4),D,T0))
 start=time.perf_counter()
 try:
  coarse=fpfh_registration(source,target,cfg,seed) if method=='fpfh' else learned_registration(pair,cfg,seed,directory/'worker')
  row['coarse_native']=dataclasses.asdict(coarse);S=coarse.transform.copy();S[:3,3]/=scale
  row['coarse_transform_metric']=S;row['coarse_errors']=evaluate(S,D,T0)
  final=LocalRegistration(source,target,cfg.local,.5).align('plane_icp',S)
  row.update(status='ok',final=dataclasses.asdict(final),final_errors=evaluate(final.transform,D,T0),effective_original_frame_transform=final.transform@D)
 except Exception as e:row.update(status='failed',failure_category=getattr(e,'category','technical_error'),error=str(e),traceback=traceback.format_exc())
 row['wall_s']=time.perf_counter()-start;write_json(directory/'result.json',row)
 print(loc,variant,method,row['status'],row.get('final_errors',{}).get('translation_error_m'),row.get('final_errors',{}).get('success_1m_5deg'),flush=True)
 return row

if __name__=='__main__':main()
