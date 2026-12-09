"""Read an extracted extension directory and write supplementary tables to a fresh directory."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt
if not __debug__: raise RuntimeError("Assertions required")
e,out=map(Path,sys.argv[1:])
out.mkdir()
read=lambda p:json.loads(p.read_text())
def table(name,keys):
 d=pd.read_csv(e/'tables'/(name+'.csv'),dtype={'scan':str})
 assert not d.duplicated(keys).any()
 return d.set_index(keys)
keys=['stage','scan','method']
L=table('local_trials',keys+['trial'])
B=table('global_decisions',keys)
A=table('ablation_decisions',keys)
def pose(x):
 t=np.asarray(x)
 assert t.shape==(4,4) and np.isfinite(t).all() and np.allclose(t[3],[0,0,0,1])
 r=t[:3,:3]
 assert np.linalg.det(r)>0 and np.max(abs(r.T@r-np.eye(3)))<.001
 return t
def ok(a,b):
 if b is None:return False
 d=np.linalg.solve(a,pose(b))
 return np.linalg.norm(d[:3,3])<1 and abs(Rotation.from_matrix(d[:3,:3]).as_euler('ZYX',degrees=True)[0])<5
local=[];glob=[];cache={};perm=[]
for site in read(e/'schedule.json'):
 i=site['scan']
 for s in sorted(site['stages'],key=lambda x:x!='primary'):
  q=read(e/'local'/s/(i+'.json'));M=q['methods'];G=pose(q['G'])
  P=pose(M['plane_icp']['reference']['transform']);valid=not M['plane_icp']['flags']
  common=all(not v['flags'] for v in M.values())
  for m,v in M.items():
   T=pose(v['reference']['transform'])
   for r in v['rows']:
    b=r['result'];X=pose(b['transform']);k=i,m,r['id']
    if s=='primary':cache[k]=X
    if r['reused_zero']:continue
    z=L.loc[(s,*k)]
    own,plane,g=[ok(a,X) for a in [T,P,G]]
    assert (own,plane,common,b['converged'])==(z.success,z.common_plane_success,z.common,z.converged)
    local.append(dict(stage=s,scan=i,method=m,trial=k[-1],own=own,plane=plane,G=g,eligible=not v['flags'],valid=valid,common=common,converged=b['converged'],iteration=b['iterations'],changed=not np.array_equal(cache[k],X),inliers=b['inliers']))
  for m in ['geo','fpfh','geo_plus','fpfh_plus','normalized_native']:
   d=read(e/'global'/s/i/('geo_plus' if m=='normalized_native' else m)/'decision.json')
   if m=='normalized_native':d=d[m]
   x=d.get('result',{});X=x.get('transform');z=B.loc[s,i,m]
   assert (X is not None,ok(P,X),valid)==(z.accepted,z.success,z.eligible)
   c=x.get('candidates',[])
   for t in c:
    pose(t['coarse_transform']);pose(t['final']['transform'])
   if c:
    assert len(c)==z.refiner_calls and x['quality']['required_margin']==.10
   glob.append(dict(stage=s,scan=i,method=m,valid=valid,accepted=X is not None,plane=ok(P,X),G=ok(G,X),calls=z.refiner_calls,seconds=z.wall_s,status=x.get('quality',{}).get('status',d['status']),**{k:(len(x[k]) if isinstance(x.get(k),list) else x.get(k)) for k in ['generated_modes','unique_correspondences','sampled_pairs','compatible_pairs','verification_correspondences']}))
   if m=='geo_plus' and 'permuted_matches' in d:
    y=d['permuted_matches']['result'];Y=y['transform']
    assert ok(P,Y)==A.loc[s,i,m+'_permuted_matches'].success
    perm.append([i,valid,X is not None,ok(P,X),Y is not None,ok(P,Y),ok(G,Y)])
l,b=map(pd.DataFrame,[local,glob])
assert len(l)==len(L)==19424 and len(b)==len(B)==360
for name,d in [('local_checks',l),('global_checks',b),('shuffle',pd.DataFrame(perm,columns='scan valid accepted success shuffled_accepted shuffled_success shuffled_G'.split()))]:
 assert not d.duplicated().any()
 d.to_csv(out/(name+'.csv'),index=False)
print(l.groupby(['stage','method']).changed.agg(['sum','size']))
p=l.query("stage=='primary'");q=b.query("stage=='primary' and valid")
rows=[]
for group,h in [('common',p[p.common]),('plane eligible',p[p.valid]),('own eligible',p[p.eligible]),('all diagnostic',p)]:
 for m,v in h.groupby('method'):
  rows.append([group,m,len(v),v.own.sum(),v.plane.sum(),v.G.sum(),(v.own&v.converged).sum()])
r=pd.DataFrame(rows,columns='sample method n self_T0 plane_T0 georef self_and_converged'.split())
r.to_csv(out/'references.csv',index=False);print(r.to_string(index=False))
print(p.query("common and method=='icp' and own and not converged").iteration.value_counts())
print(q.groupby('method')[['accepted','plane','G','calls','seconds']].sum())
print(q.groupby('method').status.value_counts())
print(q[q.method.str.endswith('plus')].groupby('method')[['generated_modes','unique_correspondences','sampled_pairs','compatible_pairs','verification_correspondences']].median().to_string())
fig,ax=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
r=r.iloc[:4]
r.set_index('method')[['self_T0','plane_T0','georef','self_and_converged']].div(13.44).plot.bar(ax=ax[0],rot=0,color=['#245b82','#45a096','#e69d39','#80568c'])
ax[0].set(title='Local recovery on 20 shared sites',ylabel='Percent of 1,344 starts per method',xlabel='',ylim=(0,100))
w=q.groupby('method')[['accepted','plane']].sum()
h=pd.DataFrame({'Recovered':w.plane,'Accepted miss':w.accepted-w.plane,'No accepted pose':30-w.accepted})
h.plot.barh(stacked=True,ax=ax[1],color=['#207967','#e69d39','#d6dce4'])
ax[1].set(title='Final decisions against plane reference',xlabel='Sites out of 30',ylabel='')
ax[1].legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=3,fontsize=8)
fig.savefig(out/'comparison.png',dpi=180)
# Matched denominators, including duplicates removed on the pure yaw axis.
t=p[p.common].merge(L.reset_index()[keys+['trial','translation','yaw']],on=keys+['trial'],validate='one_to_one')
g=t.groupby(['method','translation','yaw']).plane.agg(['sum','size','mean']).reset_index()
g.to_csv(out/'shared_grid.csv',index=False)
fig,axes=plt.subplots(2,2,figsize=(9,8),layout='constrained')
for ax,(m,d) in zip(axes.flat,g.groupby('method')):
 v=d.pivot(index='yaw',columns='translation',values='mean')
 im=ax.imshow(v,origin='lower',vmin=0,vmax=1,cmap='Blues')
 ax.set(title=m,xlabel='Horizontal offset (m)',ylabel='Absolute yaw (degrees)',xticks=range(5),yticks=range(5),xticklabels=[0,2,5,10,20],yticklabels=[0,2,5,10,20])
 for z in d.itertuples():
  ax.text(v.columns.get_loc(z.translation),v.index.get_loc(z.yaw),f'{z.sum}/{z.size}',ha='center',va='center',color='white' if z.mean>.59 else 'black')
fig.suptitle('Recovery against the plane reference on 20 shared sites • zero start excluded')
fig.savefig(out/'shared_grid.png',dpi=180)
sites=read(e/'sites.json')['sites']
fig,(a,c)=plt.subplots(1,2,figsize=(10,4.6),layout='constrained')
for label,color in [('test','#bb5416'),('embargo','#245b82')]:
 for n,v in enumerate(x for x in sites if x['split']==label):
  x,y=v['xy'];u,w=v['prior']
  a.plot([x,u],[y,w],lw=.9,color='gray',alpha=.65)
  a.scatter(u,w,marker='+',color='gray')
  a.scatter(x,y,color=color,label=label if n==0 else None)
a.set(aspect='equal',xlabel='East (m)',ylabel='North (m)',title='Sites and crop centres (+)')
a.legend()
for m,d in L.reset_index().query("stage=='primary' and common").groupby('method'):
 x=np.sort(d.translation_error_m);c.step(x,np.arange(1,len(x)+1)/len(x),label=m)
c.set(xscale='log',xlabel='Translation error (m)',ylabel='Fraction at or below error',title='Own reference on the same 20 sites')
c.legend()
fig.savefig(out/'sites_errors.png',dpi=180)
for tag,ids in [('omit_calibration',[v['scan'] for v in sites if v['scan']!='02616']),('survey_test',[v['scan'] for v in sites if v['split']=='test'])]:
 for name,df in [('global',q),('local',p[p.common])]:
  df[df.scan.isin(ids)].groupby('method').agg(sites=('scan','nunique'),n=('plane','size'),plane=('plane','sum'),georef=('G','sum')).to_csv(out/(tag+'_'+name+'.csv'))
