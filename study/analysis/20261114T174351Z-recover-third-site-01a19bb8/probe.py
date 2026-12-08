from pathlib import Path
import sys,json,os,subprocess,time,traceback,dataclasses
import numpy as np
O=Path(__file__).resolve().parent;C=O.parents[1];PREV=C/'analysis/20261113T115750Z-stabilize-geotransformer-01a19bb8';B=C/'outputs/study_20_locations_20261102/primary';sys.path.insert(0,str(PREV))
from stable_geo import canonicalize,geometry_score,config
from scipy.spatial import cKDTree
from lidar_study.geometry import transform_points,rigid_transform
from lidar_study.registration import LocalRegistration
from lidar_study.storage import write_json,file_hash
from run_stability import err,read

def infer(pair,work,seed,neighbors=64):
 work.mkdir();cfg=config();request={'repository':cfg.learned.repository,'checkpoint':cfg.learned.checkpoint,'pair':str(pair.resolve()),'output':str((work/'prediction.json').resolve()),'point_limit':cfg.learned.point_limit,'attention_chunk_size':cfg.learned.attention_chunk_size,'deterministic':True,'neighbor_limits':[neighbors]*5,'seed':seed,'export_correspondences':str((work/'correspondences.npz').resolve())};write_json(work/'request.json',request)
 env=dict(os.environ,OMP_NUM_THREADS=str(cfg.local.threads),OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONPATH=str(C/'src'))
 p=subprocess.run([cfg.learned.python,str(O/'export_worker.py'),str(work/'request.json')],capture_output=True,text=True,env=env,timeout=180);(work/'worker.log').write_text(p.stdout+p.stderr)
 if p.returncode:raise RuntimeError(f'worker exit{p.returncode}; see {work}')
 return read(work/'prediction.json')

def run_one(loc,yaw,neighbors,root,scale=.5,phase=(0,0,0)):
 with np.load(B/'pairs'/f'{loc}.npz') as f:src,tgt=f['source'],f['target']
 D=rigid_transform((20,0,0),45);ss=transform_points(src,D);T0=np.array(read(B/'records'/loc/'plane_icp__reference.json')['transform']);seed=read(B/'records'/loc/'geotransformer__fixed_pair.json')['coarse_result']['details']['seed']
 a,A,_=canonicalize(ss,True);b,Bt,_=canonicalize(tgt);H=rigid_transform((0,0,0),yaw);A=H@A;srcnet=transform_points(a,H)*scale+np.array(phase);tgtnet=b*scale
 d=root/f'{loc}_n{neighbors}_yaw{yaw}_s{scale:g}';d.mkdir();pair=d/'input.npz';np.savez_compressed(pair,source=srcnet,target=tgtnet);row={'location':loc,'heading':yaw,'neighbors':neighbors,'scale':scale,'phase':phase,'A':A,'B':Bt,'D':D,'T0':T0,'seed':seed,'input_sha256':file_hash(pair)};start=time.perf_counter()
 try:
  pred=infer(pair,d/'worker',seed,neighbors);Tc=np.array(pred['transform']);Tc[:3,3]-=Tc[:3,:3]@np.array(phase);Tc[:3,3]/=scale;S=np.linalg.inv(Bt)@Tc@A;local=LocalRegistration(ss,tgt,config().local,.5);final=local.align('plane_icp',S)
  row.update(status='ok',native=pred,coarse_transform=S,coarse_errors=err(S,D,T0),final=dataclasses.asdict(final),final_errors=err(final.transform,D,T0),geometry=geometry_score(ss,cKDTree(tgt),final.transform))
  # Evaluation-only correspondence quality, never consumed by inference or ranking.
  with np.load(d/'worker/correspondences.npz') as z:
   cs=(z['src_corr_points']-np.array(phase))/scale;ct=z['ref_corr_points']/scale;cs=transform_points(cs,np.linalg.inv(A));ct=transform_points(ct,np.linalg.inv(Bt));delta=np.linalg.norm(transform_points(cs,T0@np.linalg.inv(D))-ct,axis=1)
   row['correspondence_evaluation']={'count':len(delta),'within1m':int(np.sum(delta<1)),'within3m':int(np.sum(delta<3)),'median_residual_m':float(np.median(delta))}
   np.savez_compressed(d/'correspondences_metric.npz',source=cs,target=ct,scores=z['corr_scores'])
  if neighbors==64:
   old=read(PREV/'discovery'/f'{loc}_pose0'/f's0.5_yaw{yaw}'/'result.json');row['parity_max_matrix_difference']=float(np.max(np.abs(np.array(pred['transform'])-np.array(old['native']['transform']))))
 except Exception as e:row.update(status='failed',error=str(e),traceback=traceback.format_exc())
 row['wall_s']=time.perf_counter()-start;write_json(d/'result.json',row);print(loc,neighbors,yaw,row['status'],row.get('final_errors',{}).get('translation_error_m'),row.get('correspondence_evaluation'),flush=True);return row
if __name__=='__main__':
 out=O/'probe';out.mkdir(exist_ok=False);jobs=[('location_000',90,64),('location_001',270,64),('location_002',90,64)]+[('location_002',y,n) for n in [128,256] for y in [0,90,180,270]]
 write_json(out/'plan.json',{'jobs':jobs,'count':len(jobs),'reference':'original plane ICP T0 evaluation only','selection':'all three already-used development sites; support sweep focuses known failed002','new_worker':'exact previous worker plus post-inference correspondence export; original files unchanged','no_training':True,'worker_hash':file_hash(O/'export_worker.py')});rows=[]
 for loc,y,n in jobs:rows.append(run_one(loc,y,n,out));write_json(out/'records.json',rows)
 write_json(out/'completion.json',{'state':'complete','network_calls':len(rows),'technical_failures':sum(r['status']!='ok' for r in rows)})
