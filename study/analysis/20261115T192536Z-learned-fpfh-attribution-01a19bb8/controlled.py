from pathlib import Path
import sys,time,json,traceback
N=Path(__file__).resolve().parent;C=N.parents[1];PREV=C/'analysis/20261114T174351Z-recover-third-site-01a19bb8';sys.path.insert(0,str(PREV))
from probe import *
PREV=N.parent/'20261114T174351Z-recover-third-site-01a19bb8'
from consensus import recover
from reliability import assess
import open3d as o3d

def matches(source,target,normal_radius=2.,feature_radius=5.,mutual=False):
 start=time.perf_counter();features=[];valid=[]
 for points in [source,target]:
  cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points,dtype=np.float64)))
  cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius,max_nn=30));cloud.orient_normals_to_align_with_direction(np.array([0.,0.,1.]))
  f=np.asarray(o3d.pipelines.registration.compute_fpfh_feature(cloud,o3d.geometry.KDTreeSearchParamHybrid(radius=feature_radius,max_nn=100)).data).T.copy();ix=np.flatnonzero(np.isfinite(f).all(axis=1)&(np.linalg.norm(f,axis=1)>0));features.append(f[ix]);valid.append(ix)
 if not len(valid[0]) or not len(valid[1]):return np.empty((0,3)),np.empty((0,3)),np.empty(0),{'empty_descriptors':True,'wall_s':time.perf_counter()-start}
 distances,j=cKDTree(features[1]).query(features[0],k=1,workers=1);i=np.arange(len(j))
 if mutual:
  back=cKDTree(features[0]).query(features[1],k=1,workers=1)[1];mask=back[j]==i;i,j=i[mask],j[mask]
 a=np.asarray(source)[valid[0][i]];b=np.asarray(target)[valid[1][j]]
 return a,b,np.ones(len(a)),{'normal_radius_m':normal_radius,'feature_radius_m':feature_radius,'mutual':mutual,'normal_max_nn':30,'feature_max_nn':100,'normal_orientation':'+Z as existing baseline','source_descriptors':len(valid[0]),'target_descriptors':len(valid[1]),'matches':len(a),'matching':'raw Euclidean33D nearest neighbor; uniform scores','wall_s':time.perf_counter()-start}

def solve(source,target,a,b,w):
 r=recover(source,target,a,b,w,seed=20261114,draws=32768,verify_cap=4096,keep_modes=128,refine_count=32);r['quality']=assess(r['candidates'],source.mean(axis=0));return r

def evaluate(r,D,T0,a=None,b=None):
 q=r['quality'];row={'status':r['status'],'quality':q['status'],'accepted':q['transform'] is not None,'accepted_success':False,'candidate_count':len(r['candidates'])}
 if q['proposal'] is not None:
  row['proposal_errors']=err(q['proposal'],D,T0);row['accepted_success']=bool(row['accepted'] and row['proposal_errors']['success_full_rotation'])
 if a is not None:
  delta=np.linalg.norm(transform_points(a,T0@np.linalg.inv(D))-b,axis=1);row['correspondence_evaluation']={'count':len(a),'within1m':int(np.sum(delta<1)),'within3m':int(np.sum(delta<3))}
 row['candidates']=[]
 for c in r['candidates']:
  x={'candidate':c['candidate'],'status':c['status']}
  if c['status']=='ok':x.update(coarse_errors=err(c['coarse_transform'],D,T0),final_errors=err(c['final']['transform'],D,T0))
  row['candidates'].append(x)
 return row

def old_input(loc):
 d=PREV/'entrypoint_validation'/loc;p=read(d/'policy.json');A=np.array(p['source_pretransform']);Bt=np.array(p['target_pretransform'])
 with np.load(d/'input.npz') as z:s=transform_points(z['source']/.5,np.linalg.inv(A));t=transform_points(z['target']/.5,np.linalg.inv(Bt))
 e=next(e for e in read(PREV/'entrypoint_validation/evaluation.json') if e['location']==loc);return s,t,np.array(e['D']),np.array(e['T0'])
