"""Read frozen results and verify denominators, matrices and paired grid alignment."""
from common import *
from lidar_study.geometry import pose_errors,fit_metrics,transform_points
from scipy.spatial import cKDTree
import pandas as pd
from itertools import combinations
import json,hashlib
T=ROOT/'tables'
T.mkdir(exist_ok=True)
def save(name,rows):
    frame=pd.DataFrame(rows)
    frame.to_csv(T/f'{name}.csv',index=False)
    return frame

def record_pose(label,method,enc,T0,s,tree,sec=None):
    X=enc.get('transform')
    row=dict(label,method=method,accepted=X is not None,wall_s=sec,success=False,relaxed=False,success_so3=False)
    if X is not None:
        e=pose_errors(np.linalg.inv(T0)@np.asarray(X))
        row.update(e,success=e['success_1m_5deg'],relaxed=e['success_2m_10deg'],
            success_so3=e['translation_error_m']<1 and e['rotation_error_deg']<5)
        row.update(fit_metrics(transform_points(s,np.asarray(X)),tree))
    return row

def binary_agreement(a,b):
    return dict(n=len(a),both=int((a&b).sum()),only_a=int((a&~b).sum()),only_b=int((~a&b).sum()),neither=int((~a&~b).sum()))

def main():
    manifest=read_json(ROOT/'freeze.json'); hashes=manifest['hashes']
    changed=[p for p,h in hashes.items() if file_hash(Path(p))!=h]
    assert not changed,changed
    schedule=read_json(ROOT/'schedule.json');sites=read_json(ROOT/'sites.json')['sites']
    locals_,globals_,refs,exposures,matching,failures,networks=[],[],[],[],[],[],[]
    ablations=[];expected_local=0;checked=0;max_diff=0.
    all_ids={}
    for r,site in zip(schedule,sites,strict=True):
        scan=r['scan'];assert scan==site['scan']
        xy=np.array(site['xy']);block='_'.join(map(str,np.floor(xy/80).astype(int)))
        ids=np.load(ROOT/'labels/primary'/f'{scan}_als_ids.npy');all_ids[scan]=ids
        pm=read_json(ROOT/'labels/primary'/f'{scan}.json')
        exposures.append(dict(scan=scan,block=block,prior_error_m=pm['prior_error_xy_m'],prior_frame=site['prior_frame'],
            survey_split=site['split'],previous_sensor1_scoring=True,nearest_prior_or_selected_m=site['nearest_known_or_preceding_m'],
            nearest_old_crop_fraction=pm['max_old_target_fraction']))
        for stage in r['stages']:
            ps=pair_stage(stage);meta=read_json(ROOT/'labels'/ps/f'{scan}.json')
            lp=ROOT/'local'/stage/f'{scan}.json';local=read_json(lp)
            file=ROOT/'inputs'/ps/f'{scan}.npz'
            assert file_hash(file)==meta['sha256']==local['input_sha256']
            with np.load(file) as f:
                assert set(f.files)=={'source','target'}
                s,t=f['source'],f['target']
            tree=cKDTree(t);methods=local['methods'];plane=methods['plane_icp']
            common=all(not entry['flags'] for entry in methods.values())
            geom=dict(georef_overlap=local['geofit']['overlap_1m'],block=block,stage=stage,scan=scan)
            expected={x['id']:np.array(x['init']) for x in plane['rows']};expected_local+=len(expected)*4
            plane_T=np.array(plane['reference']['transform'])
            for method,entry in methods.items():
                T0=np.array(entry['reference']['transform'])
                reliable=not entry['flags']
                refs.append(dict(geom,method=method,eligible=reliable,flags='|'.join(entry['flags']),**entry['ref_shift'],
                    prep_s=local['preprocess_s'],overlap=entry['ref_fit']['overlap_1m']))
                assert len(entry['rows'])==len(expected)
                for row in entry['rows']:
                    assert np.array_equal(row['init'],expected[row['id']])
                    if row.get('reused_zero'):continue
                    result=row.get('result',{})
                    d=dict(geom,method=method,trial=row['id'],translation=row['translation'],yaw=row['yaw'],eligible=reliable,
                        common=common,success=False,relaxed=False,common_plane_success=False,plane_eligible=not plane['flags'],success_so3=False)
                    if 'transform' in result:
                        X=np.array(result['transform']);delta=np.linalg.inv(T0)@X
                        ecc=row['error']
                        diff=abs(np.linalg.norm(delta[:3,3])-ecc['translation_error_m'])
                        max_diff=max(max_diff,diff);assert diff<1e-7
                        assert (np.linalg.norm(delta[:3,3])<1 and abs(np.rad2deg(np.arctan2(delta[1,0],delta[0,0])))<5)==ecc['success_1m_5deg']
                        checked+=1
                        d.update(ecc,success=ecc['success_1m_5deg'],relaxed=ecc['success_2m_10deg'],
                                common_plane_success=pose_errors(np.linalg.inv(plane_T)@X)['success_1m_5deg'],
                                success_so3=ecc['translation_error_m']<1 and ecc['rotation_error_deg']<5,
                                solver_s=result['runtime_s'],converged=result['converged'],**row['fit'])
                    else: failures.append(dict(geom,method=method,kind='local',detail=row.get('failure')))
                    locals_.append(d)
            base=dict(geom,eligible=not plane['flags'],ref_flags='|'.join(plane['flags']),prep_s=meta['prep_s'])
            for method in ['fpfh','geo','fpfh_plus','geo_plus']:
                path=ROOT/'global'/stage/scan/method/'decision.json'
                decision=read_json(path);descriptor=read_json(Path(decision['descriptor']))
                x=decision.get('result',{})
                assert descriptor['input_sha256']==meta['sha256']
                cost=descriptor['wall_s']+decision.get('wall_s',0)
                key=dict(base,descriptor_s=descriptor['wall_s'],solver_s=decision.get('wall_s',0),
                    refiner_iterations=x.get('final',{}).get('iterations'),status=decision['status'],
                    refiner_calls=len(x['candidates']) if 'candidates' in x else int('final' in x))
                globals_.append(record_pose(key,method,x,plane_T,s,tree,cost))
                if not x.get('transform') or decision['status']!='ok':
                    failures.append(dict(geom,method=method,kind='global',detail=decision.get('error') or x.get('quality',{}).get('status') or decision['status']))
                if ps==stage and method in {'geo','geo_plus'} and descriptor['status']=='ok':
                    pred=descriptor['result'].get('details') if method=='geo' else descriptor['result']['prediction']
                    assert pred['checkpoint_sha256']==file_hash_cached and not pred['training'] and pred['reference_correspondences_disabled']
                    networks.append(dict(geom,method=method,**{k:pred.get(k) for k in ('inference_s','model_load_s','preprocessing_s','peak_gpu_memory_bytes','gpu','correspondences','upstream_commit')}))
                if method=='geo_plus' and 'normalized_native' in decision:
                    y=decision['normalized_native']; globals_.append(record_pose(dict(key,status=y['status'],solver_s=y['wall_s'],refiner_calls=1),
                        'normalized_native',y.get('result',{}),plane_T,s,tree,descriptor['wall_s']+y['wall_s']))
                if method in {'geo','fpfh'}:
                    ablations.append(record_pose(base,method+'_coarse',descriptor.get('result',{}),plane_T,s,tree))
                if method.endswith('_plus') and stage=='primary':
                    candidates=x.get('candidates',[])
                    variants={'unguarded':x.get('quality',{}).get('proposal')}
                    if candidates:
                        first=candidates[0]
                        variants.update(first_screened_coarse=first['coarse_transform'],
                            first_screened_icp=first.get('final',{}).get('transform'))
                        best=min((v for v in candidates if v['status']=='ok'),key=lambda v:(v['final_geometry']['capped_mse_3m'],v['candidate']),default=None)
                        if best: variants['chosen_before_icp']=best['coarse_transform']
                    for v in ['unguarded','first_screened_coarse','first_screened_icp','chosen_before_icp']:
                        ablations.append(record_pose(base,method+'_'+v,{'transform':variants.get(v)},plane_T,s,tree))
                    for v in ['vertical_misalignment_30deg','permuted_matches','uniform_weights']:
                        if v in decision: ablations.append(record_pose(base,method+'_'+v,decision[v].get('result',{}),plane_T,s,tree))
                    pairs=Path(decision['descriptor']).parent/'features/matches.npz'
                    if pairs.exists():
                        with np.load(pairs) as f: distances=np.linalg.norm(transform_points(f['source'],plane_T)-f['target'],axis=1)
                        matching.append(dict(base,method=method,n=len(distances),within1m=int((distances<1).sum()),within3m=int((distances<3).sum())))
    local=save('local_trials',locals_);glob=save('global_decisions',globals_)
    save('reference_quality',refs);save('locations',exposures);save('failures_and_rejections',failures);save('network_calls',networks);save('correspondence_quality',matching)
    ab=save('ablation_decisions',ablations)
    overlaps=[]
    for a,b in combinations(all_ids,2):
        inter=len(np.intersect1d(all_ids[a],all_ids[b],assume_unique=True))
        overlaps.append(dict(a=a,b=b,shared_points=inter,jaccard=inter/(len(all_ids[a])+len(all_ids[b])-inter)))
    save('paired_crop_overlaps',overlaps)
    core=local[local.eligible]
    for name,cols in [('local_grid',['stage','method','translation','yaw']),('local_site',['stage','method','scan']),('local_summary',['stage','method'])]:
        core.groupby(cols).agg(n=('success','size'),sites=('scan','nunique'),success=('success','sum'),relaxed=('relaxed','sum'),rate=('success','mean'),median_solver_s=('solver_s','median')).reset_index().to_csv(T/f'{name}.csv',index=False)
    def summarize(frame,name):
        a=frame.groupby(['stage','method']).agg(attempts=('success','size'),eligible=('eligible','sum'),returned=('accepted','sum'))
        b=frame[frame.eligible].groupby(['stage','method']).agg(success=('success','sum'),relaxed=('relaxed','sum'),success_so3=('success_so3','sum'),returned_eligible=('accepted','sum'),median_translation_returned_m=('translation_error_m','median'))
        if 'wall_s' in frame and name=='global_summary':
            a['median_descriptor_plus_solver_s']=frame.groupby(['stage','method']).wall_s.median()
        a.join(b).reset_index().to_csv(T/f'{name}.csv',index=False)
    summarize(glob,'global_summary');summarize(ab,'ablation_summary')
    shared=local[local.common]
    shared.groupby(['stage','method']).agg(n=('success','size'),sites=('scan','nunique'),own_ref_success=('success','sum'),shared_plane_ref_success=('common_plane_success','sum')).to_csv(T/'matched_local.csv')
    local.groupby(['stage','method']).agg(attempts=('success','size'),eligible=('eligible','sum')).to_csv(T/'local_denominators.csv')
    paired=[]
    for stage in glob.stage.unique():
        wide=glob[(glob.stage==stage)&glob.eligible].pivot(index='scan',columns='method',values='success')
        for a,b in combinations(wide.columns,2):
            both=wide[[a,b]].dropna()
            paired.append(dict(stage=stage,a=a,b=b,**binary_agreement(both[a].astype(bool),both[b].astype(bool))))
    save('paired_global',paired)
    primary=core[core.stage=='primary'].copy()
    primary['overlap_bin']=pd.cut(primary.georef_overlap,[0,.25,.5,.75,1],include_lowest=True)
    primary.groupby(['method','overlap_bin'],observed=True).agg(trials=('success','size'),sites=('scan','nunique'),rate=('success','mean')).to_csv(T/'local_by_overlap.csv')
    g=glob[(glob.stage=='primary')&glob.eligible].copy()
    g['overlap_bin']=pd.cut(g.georef_overlap,[0,.25,.5,.75,1],include_lowest=True)
    g.groupby(['method','overlap_bin'],observed=True).agg(sites=('success','size'),success=('success','sum')).to_csv(T/'global_by_overlap.csv')
    g.groupby(['block','method']).agg(sites=('success','size'),success=('success','sum')).to_csv(T/'spatial_block_results.csv')
    ranges=[]
    for (method,yaw),grp in primary.groupby(['method','yaw']):
        rates=grp.groupby('translation').success.mean().sort_index()
        prefix=[]
        for x,rate in rates.items():
            if rate<.5:break
            prefix.append(x)
        ranges.append(dict(method=method,yaw=yaw,largest_contiguous_m=max(prefix) if prefix else None,first_nonzero_translation=bool(yaw==0),rates=rates.to_dict()))
    save('empirical_ranges',ranges)
    # A local-to-global rescue event is counted once per site and local method at a specified grid cell.
    rescue=[]
    for (method,scan,tr,ang),h in primary[primary.plane_eligible].groupby(['method','scan','translation','yaw']):
        for row in g[g.scan==scan].itertuples():
            rescue.append(dict(local_method=method,scan=scan,translation=tr,yaw=ang,global_method=row.method,
                local_starts=len(h),failed_local_starts=int((~h.common_plane_success).sum()),global_success=row.success))
    save('rescue_by_site_and_cell',rescue)
    write_json(ROOT/'verification.json',dict(verified_at=stamp(),frozen_hashes=len(hashes),changed=changed,
        local_nonzero_transforms_checked=checked,max_residual_translation_diff=max_diff,expected_including_zero=expected_local,
        nonzero_local_rows=len(local),site_stage_cells=len(refs)//4,global_method_decisions=len(glob),ablation_rows=len(ab),sites=len(sites),
        known_transform_controls={p.stem:read_json(p)['passed'] for p in (ROOT/'control').glob('*.json')},
        exact_target_pair_comparisons=len(overlaps),unique_network_calls=len(networks),technical_failures=sum(1 for z in failures if 'technical_error' in str(z))))
file_hash_cached='39cd6a01de6430c656eb8c9d67997f334f0a38c446dd8884b16a654e2b233237'
if __name__=='__main__':main()
