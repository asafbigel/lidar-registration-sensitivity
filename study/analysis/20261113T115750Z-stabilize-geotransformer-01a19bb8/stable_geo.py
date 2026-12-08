"""Experimental integration wrapper; uses frozen pretrained GeoTransformer, no labels.
Yaw canonicalization assumes known vertical. Not general SE(3) invariance or held-out evidence.
"""
from pathlib import Path
import sys, json, time, dataclasses, traceback
import numpy as np
from scipy.spatial import cKDTree
C=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(C/'src'))
sys.path.insert(0,str(C/'analysis/20261111T094531Z-global-registration-diagnosis-01a19bb8'))
from run_diagnostics import config
from lidar_study.registration import learned_registration,LocalRegistration
from lidar_study.geometry import transform_points,rigid_transform,validate_transform
from lidar_study.storage import write_json,file_hash

def canonicalize(points,source=False):
 p=np.asarray(points,dtype=np.float64);center=p.mean(axis=0);q=p-center;R=np.eye(3);stats={}
 if source:
  vals,vecs=np.linalg.eigh(q[:,:2].T@q[:,:2]/len(q));axis=vecs[:,-1]
  projection=q[:,:2]@axis;moment=float(np.mean(projection**3))
  if moment<0:axis=-axis
  angle=np.arctan2(axis[1],axis[0]);R=rigid_transform((0,0,0),-np.rad2deg(angle))[:3,:3]
  stats={'xy_eigenvalues':vals.tolist(),'relative_eigen_gap':float((vals[-1]-vals[0])/max(vals[-1],1e-12)),'abs_third_moment':abs(moment),'assumes_known_vertical':True}
 T=np.eye(4);T[:3,:3]=R;T[:3,3]=-R@center
 return transform_points(p,T),T,stats

def geometry_score(source,target_tree,T):
 d=target_tree.query(transform_points(source,T),workers=1)[0]
 return {'capped_mse_3m':float(np.mean(np.minimum(d,3.)**2)),'source_coverage_1m':float(np.mean(d<=1)),'source_coverage_3m':float(np.mean(d<=3)),'median_distance_m':float(np.median(d))}

def generate(source,target,root,seed,scales=(.5,.25),headings=(0,90,180,270)):
 """No reference transform or perturbation is accepted by this inference API."""
 root=Path(root);root.mkdir(parents=True,exist_ok=False)
 src,A,stats=canonicalize(source,True);ref,B,_=canonicalize(target,False)
 cfg=config();cfg.learned.deterministic=True
 local=LocalRegistration(source,target,cfg.local,.5);tree=cKDTree(target);records=[]
 write_json(root/'input_metadata.json',dict(source_canonical_transform=A,target_center_transform=B,canonical_stats=stats,selection='minimum source-to-target capped squared distance at 3m AFTER same plane ICP',scale_grid=scales,heading_grid=headings,reference_access=False,config=cfg.as_dict()))
 for scale in scales:
  for yaw in headings:
   key=f's{scale:g}_yaw{yaw:g}';d=root/key;d.mkdir();H=rigid_transform((0,0,0),yaw);As=H@A
   pair=d/'input.npz';np.savez_compressed(pair,source=transform_points(src,H)*scale,target=ref*scale)
   row={'candidate':key,'scale':scale,'heading_deg':yaw,'source_pretransform':As,'target_pretransform':B,'input_sha256':file_hash(pair),'seed':seed};start=time.perf_counter()
   try:
    coarse=learned_registration(pair,cfg,seed,d/'worker');row['native']=dataclasses.asdict(coarse)
    Tc=coarse.transform.copy();Tc[:3,3]/=scale
    S=validate_transform(np.linalg.inv(B)@Tc@As);row['coarse_transform']=S;row['coarse_geometry']=geometry_score(source,tree,S)
    final=local.align('plane_icp',S);row['final']=dataclasses.asdict(final);row['final_geometry']=geometry_score(source,tree,final.transform);row['status']='ok'
   except Exception as e:row.update(status='failed',error=str(e),failure_category=getattr(e,'category','technical_error'),traceback=traceback.format_exc())
   row['wall_s']=time.perf_counter()-start;write_json(d/'result.json',row);records.append(row)
   print(root.name,key,row['status'],row.get('final_geometry',{}).get('capped_mse_3m'),flush=True)
 valid=[r for r in records if r['status']=='ok'];ordered=sorted(valid,key=lambda r:(r['final_geometry']['capped_mse_3m'],r['candidate']))
 selected=ordered[0] if ordered else None
 result={'status':'ok' if selected else 'failed','selected_candidate':selected['candidate'] if selected else None,'transform':selected['final']['transform'] if selected else None,'selected_score':selected['final_geometry'] if selected else None,'score_gap':ordered[1]['final_geometry']['capped_mse_3m']-ordered[0]['final_geometry']['capped_mse_3m'] if len(ordered)>1 else None,'candidates':records,'total_wall_s':sum(r['wall_s'] for r in records),'selection_uses_reference':False,'no_identity_fallback':True}
 write_json(root/'selection.json',result);return result
