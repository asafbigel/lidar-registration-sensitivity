"""Frozen evaluation adapter. Inference receives arrays/config only, never T0 or labels."""
from pathlib import Path
import sys,os,json,time,copy,dataclasses,traceback,hashlib
import numpy as np
N=Path(__file__).resolve().parent; C=N.parents[1]; B=C/'outputs/study_20_locations_20261102'
D15=C/'analysis/20261115T192536Z-learned-fpfh-attribution-01a19bb8'
sys.path.insert(0,str(C/'src'));sys.path.insert(0,str(D15))
import controlled as ctl
import consensus
from stable_geo import canonicalize,geometry_score
from probe import infer,config
from reliability import assess
from lidar_study.geometry import rigid_transform,transform_points,pose_errors,validate_transform
from lidar_study.registration import LocalRegistration
from lidar_study.storage import write_json,file_hash
from scipy.spatial import cKDTree

def read(p):return json.loads(Path(p).read_text())
def cfg(stage='primary'):
 c=config();c.local.max_correspondence_distance_m={'gate_1.5m':1.5,'gate_6m':6.}.get(stage,3.);return c

def inputs(stage,loc):
 pair_stage=stage if stage in ['primary','voxel_1m','cap_10000','prior_10m'] else 'primary'
 p=B/pair_stage/'pairs'/f'{loc}.npz'
 with np.load(p,allow_pickle=False) as z:s,t=z['source'].copy(),z['target'].copy()
 D=rigid_transform((20,0,0),45) if stage=='pose20_yaw45' else np.eye(4)
 if stage=='shuffle_only':
  rng=np.random.default_rng(20261118);s=s[rng.permutation(len(s))];t=t[rng.permutation(len(t))]
 s=transform_points(s,D)
 ref_stage=stage if stage in ['primary','gate_1.5m','gate_6m','voxel_1m','cap_10000','prior_10m'] else 'primary'
 r=read(B/ref_stage/'records'/loc/'plane_icp__reference.json')
 return s,t,D,r,p

def feature_pack(source,target,root,method):
 root=Path(root)
 if (root/'complete.json').exists():
  with np.load(root/'matches.npz') as z:a,b,w=z['source'],z['target'],z['scores']
  return a,b,w,read(root/'complete.json')
 root.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
 np.savez_compressed(root/'metric_input.npz',source=source,target=target)
 if method=='fpfh':
  a,b,w,details=ctl.matches(source,target,normal_radius=4.,feature_radius=10.,mutual=False)
  meta={'feature_details':details}
 else:
  src,A,stats=canonicalize(source,True);ref,Bt,_=canonicalize(target);H=rigid_transform((0,0,0),90);A=H@A
  pair=root/'input.npz';np.savez_compressed(pair,source=transform_points(src,H)*.5,target=ref*.5)
  pred=infer(pair,root/'worker',20261114,64)
  with np.load(root/'worker/correspondences.npz') as z:
   a=transform_points(z['src_corr_points']/.5,np.linalg.inv(A));b=transform_points(z['ref_corr_points']/.5,np.linalg.inv(Bt));w=z['corr_scores']
  T=np.array(pred['transform']);T[:3,3]/=.5;S=np.linalg.inv(Bt)@T@A
  meta={'prediction':pred,'source_pretransform':A,'target_pretransform':Bt,'native_coarse_transform':S,'canonical_stats':stats,'scale':.5,'heading':90,'neighbor_limits':[64]*5}
 np.savez_compressed(root/'matches.npz',source=a,target=b,scores=w)
 meta.update(method=method,descriptor_wall_s=time.perf_counter()-start,source_hash=hashlib.sha256(source.tobytes()).hexdigest(),target_hash=hashlib.sha256(target.tobytes()).hexdigest(),input_sha256=file_hash(root/'metric_input.npz'),uses_reference=False)
 write_json(root/'complete.json',meta);return a,b,w,meta

def solve(source,target,a,b,w,stage='primary',seed=20261114):
 consensus.config=lambda:cfg(stage)
 r=consensus.recover(source,target,a,b,w,seed=seed,draws=32768,verify_cap=4096,keep_modes=128,refine_count=32)
 r['quality']=assess(r['candidates'],source.mean(axis=0));r['proposal_transform']=r.get('transform');r['transform']=r['quality']['transform'];return r

def refine_saved_modes(source,target,base,stage):
 start=time.perf_counter();local=LocalRegistration(source,target,cfg(stage).local,.5);tree=cKDTree(target);candidates=[]
 for i,m in enumerate(base['generated_modes'][:32]):
  r={'candidate':f'gravity_ransac_{i:03}','coarse_transform':m['transform'],'votes':m['votes'],'screen_score':m['screen_score']}
  try:
   f=local.align('plane_icp',np.asarray(m['transform']));r.update(status='ok',final=dataclasses.asdict(f),final_geometry=geometry_score(source,tree,f.transform))
  except Exception as e:r.update(status='failed',error=str(e))
  candidates.append(r)
 q=assess(candidates,source.mean(axis=0));return {'status':'ok' if q['proposal'] is not None else 'no_solution','candidates':candidates,'quality':q,'transform':q['transform'],'proposal_transform':q['proposal'],'wall_s':time.perf_counter()-start,'reused_hypotheses':True,'generated_modes':base['generated_modes']}

def native(source,target,coarse,stage):
 start=time.perf_counter();local=LocalRegistration(source,target,cfg(stage).local,.5);f=local.align('plane_icp',np.asarray(coarse));g=geometry_score(source,cKDTree(target),f.transform)
 return {'status':'ok','transform':f.transform,'proposal_transform':f.transform,'coarse_transform':coarse,'final':dataclasses.asdict(f),'final_geometry':g,'wall_s':time.perf_counter()-start,'quality':{'status':'unguarded_native','transform':f.transform,'proposal':f.transform},'candidates':[]}

def evaluate(r,D,reference,source,target):
 T0=np.asarray(reference['transform']);q=r.get('quality',{});proposal=r.get('proposal_transform');accepted=r.get('transform') is not None
 e={'status':r['status'],'quality_status':q.get('status'),'accepted':accepted,'reference_eligible':reference['reference_reliable'],'reference_flags':reference.get('reference_flags'), 'D':D,'T0':T0,'reference_type':'optimizer planeICP, not independent survey truth','accepted_success_yaw':False,'accepted_success_full':False,'accepted_success_relaxed':False}
 if proposal is not None:
  P=np.asarray(proposal);errors=pose_errors(np.linalg.inv(T0)@P@D);errors['success_full_rotation']=errors['translation_error_m']<1 and errors['rotation_error_deg']<5
  e.update(proposal_errors=errors,accepted_success_yaw=accepted and errors['success_1m_5deg'],accepted_success_full=accepted and errors['success_full_rotation'],accepted_success_relaxed=accepted and errors['success_2m_10deg'],proposal_transform=P,geometry=geometry_score(source,cKDTree(target),P))
 return e

def frozen_check():
 p=read(N/'frozen_protocol.json')
 for filename,h in p['code_sha256'].items():assert file_hash(Path(filename))==h,filename
 return p
