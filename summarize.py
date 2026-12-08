"""Run beside local.csv and coarse.csv. No dataset, model or project imports."""
import csv,collections,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
a=list(csv.DictReader(open('local.csv')));b=list(csv.DictReader(open('coarse.csv')))
methods=['icp','plane_icp','gicp','vgicp'];levels=[0,2,5,10,20]
p=[r for r in a if r['stage']=='primary'];eligible=lambda r:r['eligible']=='1'
def total(v,key):return sum(int(r[key]) for r in v)
def save(name,rows):
 with open(name,'w') as f:
  w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
ids=set.intersection(*[{r['scan'] for r in p if eligible(r) and r['method']==m} for m in methods[:3]])
print('mandatory intersection',len(ids))
for m in methods[:3]:
 v=[r for r in p if r['scan'] in ids and r['method']==m];print(m,total(v,'plane_ok'),len(v))
fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained')
rows=[]
for ax,m,title in zip(axes.flat,methods,['Point-to-point ICP','Point-to-plane ICP','GICP','VGICP']):
 u=[r for r in p if r['method']==m and eligible(r)]
 z=[]
 for j,y in enumerate(levels):
  line=[]
  for k,x in enumerate(levels):
   v=[r for r in u if float(r['translation'])==x and float(r['yaw0'])==y];s=total(v,'ok');n=len(v);t=s/n if n else float('nan');line.append(t)
   ax.text(k,j,f'{s}/{n}' if n else 'ref.',ha='center',va='center',color='white' if t>.55 else '#132939',fontsize=10)
   if n:rows.append(dict(method=m,translation=x,yaw=y,sites=len(set(r['scan'] for r in v)),starts=n,success=s,relaxed=total(v,'loose'),median_m=statistics.median(float(r['d']) for r in v),median_abs_yaw=statistics.median(abs(float(r['yaw'])) for r in v)))
  z.append(line)
 im=ax.imshow(z,origin='lower',cmap='Blues',vmin=0,vmax=1,aspect='auto');ax.set(xticks=range(5),xticklabels=levels,yticks=range(5),yticklabels=levels,xlabel='Initial translation (m)',ylabel='Initial |yaw| (degrees)',title=f'{title}   ·   {len(set(r["scan"] for r in u))} eligible sites')
fig.suptitle('Munich ALS   /   Recoveries per tested start\nBelow 1 m and 5° relative to each method’s own reference',fontsize=15)
fig.colorbar(im,ax=axes,label='Recovery fraction',shrink=.7);fig.savefig('recovery.png',dpi=165);save('grid.csv',rows)
rows=[]
for stage in sorted(set(r['stage'] for r in a)-{'primary'}):
 for m in methods:
  u={(r['scan'],r['trial']):r for r in p if r['method']==m and eligible(r)}
  v={(r['scan'],r['trial']):r for r in a if r['stage']==stage and r['method']==m and eligible(r)}
  keys=u.keys()&v.keys();rows.append(dict(stage=stage,method=m,sites=len(set(i for i,j in keys)),n=len(keys),primary=sum(int(u[k]['ok']) for k in keys),variant=sum(int(v[k]['ok']) for k in keys),gains=sum(v[k]['ok']>u[k]['ok'] for k in keys),losses=sum(v[k]['ok']<u[k]['ok'] for k in keys)))
save('matched_sensitivity.csv',rows)
rows=[]
for m in methods:
 for g in ['geo','fpfh']:
  decisions={r['scan']:int(r['ok']) for r in b if r['stage']=='primary' and r['step']=='transform' and eligible(r) and r['method']==g}
  for x in levels:
   for y in levels:
    v=[r for r in p if r['scan'] in decisions and eligible(r) and r['method']==m and float(r['translation'])==x and float(r['yaw0'])==y]
    if not v:continue
    fail={r['scan'] for r in v if not int(r['plane_ok'])}
    rows.append(dict(local=m,initializer=g,translation=x,yaw=y,paired_sites=len(set(r['scan'] for r in v)),sites_with_any_local_failure=len(fail),rescued_sites=sum(decisions[i] for i in fail)))
save('rescue.csv',rows)
