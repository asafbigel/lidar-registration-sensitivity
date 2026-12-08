from common import *
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itertools import combinations
from scipy.spatial import cKDTree
T=ROOT/'tables'
def table(name):
    return pd.read_csv(T/f'{name}.csv',dtype={'scan':str})

def main():
    grid=table('local_grid')
    local=table('local_trials')
    gl=table('global_decisions')
    ref=table('reference_quality')
    ab=table('ablation_decisions')
    subjects=read_json(ROOT/'sites.json')['sites']
    sens={r['scan'] for r in subjects if r['rank']%4==1}
    primary=gl[(gl.stage=='primary')&gl.eligible]
    old=pd.read_csv(FINAL/'tables/original_vs_improved.csv')
    names={'original_fpfh':'fpfh','original_geotransformer':'geo','new_fpfh':'fpfh_plus','new_geotransformer':'geo_plus','new_normalized_native':'normalized_native'}
    old=old[old.stage=='primary'].copy()
    old['method']=old.method.map(names); old['cohort']='historical_20';old=old.rename(columns={'success_yaw':'success'})
    new=table('global_summary');new=new[new.stage=='primary'].copy();new['cohort']='prospective_32'
    cols=['cohort','method','attempts','eligible','success']
    strat=pd.concat([old[cols],new[cols]],ignore_index=True)
    strat['eligible_fraction']=strat.success/strat.eligible
    strat.to_csv(T/'combined_stratified_global.csv',index=False)
    original=pd.read_csv(FINAL/'tables/local_primary_summary.csv')
    original=original[original.cohort=='own_eligible'].assign(cohort='historical_20')
    new=table('local_summary').query("stage=='primary'").rename(columns={'n':'trials','success':'successes','sites':'locations'})
    new['cohort']='prospective_32';cols=['cohort','method','trials','successes','locations','median_solver_s']
    pd.concat([original[cols],new[cols]]).to_csv(T/'combined_stratified_local.csv',index=False)
    # Recalculate contrasts on a matched set for each sensitivity (same sites and eligible T0 in both).
    pairs=[]
    for stage in gl.stage.unique():
        if stage=='primary':continue
        for method in gl.method.unique():
            a=primary[(primary.method==method)&primary.scan.isin(sens)].set_index('scan')
            b=gl[(gl.method==method)&(gl.stage==stage)&gl.eligible].set_index('scan')
            common=a.index.intersection(b.index)
            pairs.append(dict(stage=stage,method=method,scheduled=len(sens),eligible_both=len(common),primary=int(a.loc[common].success.sum()),sensitivity=int(b.loc[common].success.sum())))
    pd.DataFrame(pairs).to_csv(T/'sensitivity_paired_sites.csv',index=False)
    # Denominators for the smaller ablation subgroup.
    full=primary[(primary.method=='geo_plus')&primary.scan.isin(sens)][['scan','success']].set_index('scan')
    variants=[]
    for m,b in ab[(ab.stage=='primary')&ab.eligible&ab.scan.isin(sens)].groupby('method'):
        b=b.set_index('scan');i=full.index.intersection(b.index);a=full.loc[i].success;c=b.loc[i].success
        variants.append(dict(method=m,scheduled=8,n=len(i),geo_full=int(a.sum()),variant=int(c.sum()),full_only=int((a&~c).sum()),variant_only=int((~a&c).sum())))
    pd.DataFrame(variants).to_csv(T/'matched_ablation_subset.csv',index=False)
    raw=local[(local.stage=='primary')&local.eligible]
    macro=raw.groupby(['method','scan']).success.mean().groupby('method').agg(['mean','median','min','max'])
    macro.to_csv(T/'equal_site_primary_distribution.csv')
    rows=[]
    for (stage,method),grp in gl.groupby(['stage','method']):
        elapsed=(grp.wall_s+grp.prep_s)
        rows.append(dict(stage=stage,method=method,n=len(grp),median_pair_prep_s=grp.prep_s.median(),median_descriptor_s=grp.descriptor_s.median(),
            median_solver_s=grp.solver_s.median(),median_warm_map_total_s=elapsed.median(),p90_warm_map_total_s=elapsed.quantile(.9),median_refiners=grp.refiner_calls.median()))
    pd.DataFrame(rows).to_csv(T/'component_times.csv',index=False)
    blocks=primary.pivot_table(index='block',columns='method',values='success',aggfunc='mean')
    blocks.to_csv(T/'equal_weight_blocks.csv')
    xy=np.array([r['xy'] for r in subjects]);oldxy=np.array([r['origin'][:2] for r in read_json(PREVIOUS/'locations.json')['locations']])
    geo=dict(nearest_new_m=cKDTree(xy).query(xy,k=2)[0][:,1].tolist(),nearest_old20_m=cKDTree(oldxy).query(xy)[0].tolist(),
        grid_blocks=len(set(local.block)),survey_split=pd.Series([r['split'] for r in subjects]).value_counts().to_dict())
    write_json(ROOT/'geography.json',geo)
    figs=ROOT/'figures';figs.mkdir(exist_ok=True)
    fig,axs=plt.subplots(2,2,figsize=(9,7),layout='constrained',sharex=True,sharey=True)
    for ax,m in zip(axs.ravel(),['icp','plane_icp','gicp','vgicp']):
        mat=grid[(grid.stage=='primary')&(grid.method==m)].pivot(index='yaw',columns='translation',values='rate').reindex(index=[0,2,5,10,20],columns=[0,2,5,10,20])
        im=ax.imshow(mat,origin='lower',vmin=0,vmax=1,cmap='viridis',aspect='auto')
        for y in range(5):
            for x in range(5):
                v=mat.iloc[y,x]
                if np.isfinite(v):ax.text(x,y,f'{100*v:.0f}',ha='center',va='center',fontsize=8,color='black' if v>.55 else 'white')
        ax.set(title=m,xticks=range(5),yticks=range(5),xticklabels=mat.columns,yticklabels=mat.index,xlabel='Initial translation (m)',ylabel='Initial yaw (degrees)')
    fig.colorbar(im,ax=axs.ravel().tolist(),label='Eligible recovery fraction')
    fig.suptitle('Munich replication · local recovery (%) · zero reference excluded')
    fig.savefig(figs/'local_recovery.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for method,g in raw.groupby('method'):
        means=g.groupby('translation').success.mean()
        axs[0].plot(means.index,means.values,'o-',label=method)
        v=np.sort(g.translation_error_m.dropna().to_numpy())
        axs[1].plot(np.maximum(v,1e-6),np.arange(1,len(v)+1)/len(v),label=method)
    axs[0].set(xlabel='Initial translation (m)',ylabel='Eligible recovery fraction',ylim=(0,1.02),title='Pooled across sampled yaw starts')
    axs[1].set(xlabel='Residual translation (m)',ylabel='Empirical cumulative fraction',xscale='log',title='Relative to each optimizer reference')
    axs[0].legend();fig.savefig(figs/'local_curves_errors.png',dpi=160);plt.close(fig)
    # Joint spatial bootstrap: resample blocks with all their sites together. Highly provisional for one route.
    diff=(primary.pivot(index=['block','scan'],columns='method',values='success').astype(int))
    rng=np.random.default_rng(20261125)
    boot=[]
    for a,b in [('geo_plus','fpfh_plus'),('geo_plus','geo'),('fpfh_plus','fpfh')]:
        z=(diff[a]-diff[b]).groupby(level='block').agg(['sum','count'])
        ix=rng.integers(0,len(z),(5000,len(z)))
        means=z['sum'].to_numpy()[ix].sum(1)/z['count'].to_numpy()[ix].sum(1)
        boot.append(dict(a=a,b=b,blocks=len(z),sites=len(diff),difference=float((diff[a]-diff[b]).mean()),low=float(np.quantile(means,.025)),high=float(np.quantile(means,.975)),equal_block_difference=(z['sum']/z['count']).mean()))
    pd.DataFrame(boot).to_csv(T/'within_route_block_bootstrap.csv',index=False)
if __name__=='__main__':main()
