"""Gravity-aware RANSAC over pretrained learned matches. No reference/initial-pose input."""
import numpy as np,time,dataclasses
from scipy.spatial import cKDTree
from probe import LocalRegistration,config,geometry_score,transform_points

def yaw_fit(src,ref,weights=None):
 w=np.ones(len(src)) if weights is None else np.asarray(weights);w=w/max(w.sum(),1e-12)
 a=np.sum(src*w[:,None],axis=0);b=np.sum(ref*w[:,None],axis=0);x=src-a;y=ref-b
 angle=np.arctan2(np.sum(w*(x[:,0]*y[:,1]-x[:,1]*y[:,0])),np.sum(w*(x[:,0]*y[:,0]+x[:,1]*y[:,1])))
 c,s=np.cos(angle),np.sin(angle);T=np.eye(4);T[:3,:3]=[[c,-s,0],[s,c,0],[0,0,1]];T[:3,3]=b-T[:3,:3]@a;return T

def recover(source,target,corr_source,corr_target,scores,seed=20261114,draws=32768,verify_cap=4096,keep_modes=128,refine_count=32):
 start=time.perf_counter();rng=np.random.default_rng(seed)
 key=np.round(np.column_stack([corr_source,corr_target]),4);_,idx=np.unique(key,axis=0,return_index=True);idx=np.sort(idx);a=np.asarray(corr_source)[idx];b=np.asarray(corr_target)[idx];w=np.maximum(np.asarray(scores)[idx],0)
 if len(a)<3:return {'status':'no_solution','transform':None,'candidates':[],'reason':'too few learned correspondences'}
 pairs=rng.integers(0,len(a),size=(draws//2,2));weighted=rng.choice(len(a),size=(draws-draws//2,2),p=w/w.sum() if w.sum()>0 else None);pairs=np.vstack([pairs,weighted]);v=a[pairs[:,1]]-a[pairs[:,0]];u=b[pairs[:,1]]-b[pairs[:,0]];la=np.linalg.norm(v[:,:2],axis=1);lb=np.linalg.norm(u[:,:2],axis=1);good=(la>5)&(lb>5)&(np.abs(la-lb)<3)&(np.abs(u[:,2]-v[:,2])<3);pairs=pairs[good];v=v[good];u=u[good]
 angles=np.arctan2(u[:,1],u[:,0])-np.arctan2(v[:,1],v[:,0]);cs=np.cos(angles);sn=np.sin(angles);Ts=np.repeat(np.eye(4)[None],len(pairs),axis=0);Ts[:,0,0]=cs;Ts[:,0,1]=-sn;Ts[:,1,0]=sn;Ts[:,1,1]=cs;ma=a[pairs].mean(axis=1);mb=b[pairs].mean(axis=1);Ts[:,:3,3]=mb-np.einsum('nij,nj->ni',Ts[:,:3,:3],ma)
 vi=np.sort(rng.choice(len(a),min(verify_cap,len(a)),replace=False));aa=a[vi];bb=b[vi];votes=[]
 for k in range(0,len(Ts),64):
  T=Ts[k:k+64];d=np.linalg.norm(np.einsum('nij,kj->nki',T[:,:3,:3],aa)+T[:,None,:3,3]-bb[None],axis=2);votes.extend(np.sum(d<3,axis=1).tolist())
 order=np.argsort(-np.asarray(votes),kind='stable');modes=[];center=np.asarray(source).mean(axis=0)
 for i in order:
  T=Ts[i];p=T[:3,:3]@center+T[:3,3];ang=np.arctan2(T[1,0],T[0,0]);near=False
  for m in modes:
   U=m['transform'];q=U[:3,:3]@center+U[:3,3];ang2=np.arctan2(U[1,0],U[0,0]);dif=np.arctan2(np.sin(ang-ang2),np.cos(ang-ang2))
   if np.linalg.norm(p-q)<2 and abs(dif)<np.deg2rad(5):near=True;break
  if near:continue
  # Re-estimate yaw/XYZ using learned correspondences only, keeping the gravity constraint.
  for _ in range(3):
   d=np.linalg.norm(transform_points(a,T)-b,axis=1);mask=d<3
   if mask.sum()<3:break
   T=yaw_fit(a[mask],b[mask],w[mask])
  modes.append({'transform':T,'votes':int(votes[i]),'sample_index':int(i)})
  if len(modes)>=keep_modes:break
 tree=cKDTree(target);si=np.sort(rng.choice(len(source),min(2000,len(source)),replace=False));sample=source[si]
 for m in modes:m['screen_score']=geometry_score(sample,tree,m['transform'])['capped_mse_3m']
 modes.sort(key=lambda m:(m['screen_score'],-m['votes'],m['sample_index']));local=LocalRegistration(source,target,config().local,.5);candidates=[]
 for i,m in enumerate(modes[:refine_count]):
  r={'candidate':f'gravity_ransac_{i:03}','coarse_transform':m['transform'],'votes':m['votes'],'screen_score':m['screen_score']}
  try:
   f=local.align('plane_icp',m['transform']);r.update(status='ok',final=dataclasses.asdict(f),final_geometry=geometry_score(source,tree,f.transform))
  except Exception as e:r.update(status='failed',error=str(e))
  candidates.append(r)
 valid=[r for r in candidates if r['status']=='ok'];best=min(valid,key=lambda r:(r['final_geometry']['capped_mse_3m'],r['candidate'])) if valid else None
 return {'status':'ok' if best else 'no_solution','transform':best['final']['transform'] if best else None,'selected_candidate':best['candidate'] if best else None,'candidates':candidates,'generated_modes':modes,'unique_correspondences':len(a),'sampled_pairs':draws,'compatible_pairs':len(Ts),'verification_correspondences':len(vi),'seed':seed,'wall_s':time.perf_counter()-start,'uses_reference':False,'known_vertical_required':True}
