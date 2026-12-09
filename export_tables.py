"""Export the five supplementary tables from the authorized extension."""
import sys
from pathlib import Path
E=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
out.mkdir()
import os,runpy
summary=Path(__file__).resolve().with_name('summarize.py')
os.chdir(out)
if not __debug__: raise RuntimeError("Assertions required")
import os,json,csv,hashlib,collections as C,numpy as n
from pathlib import Path as P
from plyfile import PlyData
from scipy.spatial.transform import Rotation
J=lambda p:json.loads(p.read_text())
H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,a):
 with open(p,'w') as f:
  w=csv.DictWriter(f,a[0]);w.writeheader();w.writerows(a)
def err(A,B):
 T=n.linalg.inv(A)@B;R=T[:3,:3];x,y,z=T[:3,3]
 assert n.max(abs(R.T@R-n.eye(3)))<.001 and n.linalg.det(R)>0 and n.allclose(T[3],[0,0,0,1])
 yaw,pitch,roll=Rotation.from_matrix(R).as_euler('ZYX',degrees=True);d=n.linalg.norm([x,y,z])
 return dict(d=d,x=x,y=y,z=z,yaw=yaw,pitch=pitch,roll=roll,angle=Rotation.from_matrix(R).magnitude()*180/n.pi,ok=int(d<1 and abs(yaw)<5),loose=int(d<2 and abs(yaw)<10))
L=[];B=[];inv=[];rows=list(csv.DictReader(open(E/'tables/local_trials.csv')));tab={(r['stage'],r['scan'],r['method'],r['trial']):r for r in rows};assert len(tab)==len(rows)
def add(root,stage,m,ids,count,plan,details):
 inv.append(dict(results=root,stage=stage,method=m,scan_ids=' '.join(sorted(ids)),sites=len(ids),observed=count,expected=plan,details=details))
sites=J(E/'sites.json')['sites']
for stage in ['primary','gate1.5','gate6','prior10','cap10k','voxel1']:
 ps='primary' if stage.startswith('gate') else stage
 ids=[r['scan'] for r in sites if stage=='primary' or r['rank']%4==1]
 assert set(ids)=={p.stem for p in (E/'local'/stage).glob('*.json')}
 counts=C.Counter()
 for i in ids:
  p=E/'inputs'/ps/(i+'.npz');h=H(p);label=J(E/'labels'/ps/(i+'.json'));q=J(E/'local'/stage/(i+'.json'));g=n.array(q['G']);ms=q['methods'];plane=ms['plane_icp']['reference']['transform']
  assert h==label['sha256']==q['input_sha256'] and n.allclose(g,label['G'])
  with n.load(p) as f:
   assert set(f.files)=={'source','target'};sizes=[len(f[k]) for k in ['source','target']]
  common=all(not r['flags'] for r in ms.values());init={}
  for m,u in ms.items():
   t=u['reference']['transform'];assert len({tuple(n.round(n.ravel(r['init']),8)) for r in u['rows']})==len(u['rows'])
   for r in u['rows']:
    key=r['id'];x=n.array(r['init']);assert n.array_equal(init.setdefault(key,x),x)
    assert abs(n.linalg.norm(x[:3,3]-g[:3,3])-r['translation'])<1e-6
    assert abs(Rotation.from_matrix(x[:3,:3]@g[:3,:3].T).magnitude()*180/n.pi-r['yaw'])<1e-6
    counts[m]+=1;T=r['result']['transform'];v=err(t,T)
    if r['reused_zero']:assert n.allclose(x,g) and n.allclose(T,t);continue
    z=tab.pop((stage,i,m,key));assert abs(float(z['translation_error_m'])-v['d'])<1e-6 and (z['success']=='True')==bool(v['ok']) and (z['relaxed']=='True')==bool(v['loose']) and (z['eligible']=='True')==(not u['flags'])
    L.append(dict(stage=stage,scan=i,block=z['block'],method=m,trial=key,translation=r['translation'],yaw0=r['yaw'],eligible=int(not u['flags']),common=int(common),plane_ok=err(plane,T)['ok'],converged=z['converged'],overlap=z['georef_overlap'],fit=z['overlap_1m'],seconds=z['solver_s'],**v,**{'geo_'+k:w for k,w in err(g,T).items()}))
  for m in ['geo','fpfh']:
   d=J(E/'global'/ps/i/m/'descriptor.json');f=J(E/'global'/stage/i/m/'decision.json');assert d['input_sha256']==h
   if m=='geo':assert str(sizes) in str(d['result'])
   counts[m]+=1
   for step in ['coarse','transform']:
    T=f.get('result',{}).get(step);assert T is not None or f['status']=='no_solution'
    B.append(dict(stage=stage,scan=i,method=m,step=step,eligible=int(not ms['plane_icp']['flags']),status=f['status'],**{prefix+k:(v if T is not None else 0 if k in ['ok','loose'] else '') for prefix,A in [('',plane),('geo_',g)] for k,v in err(A,T if T is not None else A).items()}))
 for m,cnt in counts.items():
  plan=len(ids) if m in ['geo','fpfh'] else sum(len(ms2['rows']) for i in ids for ms2 in [J(E/'local'/stage/(i+'.json'))['methods'][m]])
  assert cnt==plan;add(E,stage,m,ids,cnt,plan,'TUM ALS 2026-11-25 incl zero once. E/common.py, freeze.json, schedule.json. Checked hashes and poses. Gates reuse descriptors.')
assert not tab
write('local.csv',L);write('coarse.csv',B)
for m in sorted(set(r['method'] for r in L)):
 a=[r for r in L if r['stage']=='primary' and r['method']==m and r['eligible']];print(m,len(a),sum(r['ok'] for r in a),sum(r['loose'] for r in a),sum(r['common']*r['plane_ok'] for r in a),sum(r['ok'] and r['converged']=='False' for r in a))
for m in ['geo','fpfh']:
 for step in ['coarse','transform']:
  a=[r for r in B if r['stage']=='primary' and r['method']==m and r['eligible'] and r['step']==step];print(m,step,len(a),C.Counter(r['status'] for r in a),*[sum(r[k] for r in a) for k in ['ok','loose','geo_ok']])
g=C.defaultdict(lambda:C.Counter());refs=[];rescored=[]
for f in (E/'local').glob('*/*.json'):
 a=J(f);G0=a['G'];stage=a['stage'];i=a['scan'];ms=a['methods']
 for m,u in ms.items():
  r=u['reference'];t=r['transform'];e=err(G0,t)
  bad=not r['converged'] or r['inliers']<100 or u['ref_fit']['overlap_1m']<.1 or e['d']>2 or e['angle']>5 or r['hessian_condition'] is None or r['hessian_condition']>1e12
  assert bad==bool(u['flags'])
  refs.append(dict(stage=stage,scan=i,method=m,eligible=int(not bad),flags=' '.join(u['flags']),**e))
  if stage!='primary' or bad:continue
  for row in u['rows']:
   if row['reused_zero']:continue
   for label,A in [('own',t),('georef',G0)]:
    before=err(A,row['init']);after=err(A,row['result']['transform']);v=g[m,label,row['translation'],row['yaw']]
    v.update(n=1,improved=int(after['d']<before['d']-1e-6),worsened=int(after['d']>before['d']+1e-6),lost=int(before['ok'] and not after['ok']),gained=int(after['ok'] and not before['ok']))
 if stage=='primary':
  for m in ['geo','fpfh']:
   j=J(E/'global'/stage/i/m/'decision.json')
   if j['status']=='ok':
    assert n.array_equal(j['result']['coarse'],J(E/'global'/stage/i/m/'descriptor.json')['result']['transform'])
   elif j['status']!='no_solution':raise ValueError(j['status'])
write('reference_checks.csv',refs);write('degradation.csv',[dict(method=m,reference=l,translation=x,yaw=y,**v) for (m,l,x,y),v in g.items()])
print('Independent eligibility checks',len(refs),'primary descriptor to refiner checks',64)
runpy.run_path(str(summary))
