from common import *
import pandas as pd
from itertools import combinations
T=ROOT/'tables'
def main():
    local=pd.read_csv(T/'local_trials.csv',dtype={'scan':str})
    matched=local[(local.stage=='primary')&local.common]
    rows=[]
    for endpoint in ['success','common_plane_success']:
        wide=matched.pivot(index=['scan','trial'],columns='method',values=endpoint)
        for a,b in combinations(wide.columns,2):
            A=wide[a];B=wide[b]
            rows.append(dict(endpoint=endpoint,method_a=a,method_b=b,sites=wide.index.get_level_values('scan').nunique(),paired=len(wide),
                both=int((A&B).sum()),only_a=int((A&~B).sum()),only_b=int((B&~A).sum()),neither=int((~A&~B).sum())))
    pd.DataFrame(rows).to_csv(T/'paired_local.csv',index=False)
    site=local.groupby(['stage','method','scan']).agg(eligible=('eligible','first'),eligible_return_rate=('success','mean'),starts=('success','size')).reset_index()
    site[site.eligible].groupby(['stage','method']).agg(eligible_sites=('scan','size'),equal_site_mean=('eligible_return_rate','mean'),median_site_rate=('eligible_return_rate','median')).to_csv(T/'equal_site_local.csv')
    for name in ['local_trials','global_decisions','ablation_decisions']:
        df=pd.read_csv(T/f'{name}.csv'); valid=df[df.eligible].copy()
        for c in ['yaw_error_deg','roll_error_deg','pitch_error_deg']:valid['abs_'+c]=valid[c].abs()
        metrics=['translation_error_m','abs_yaw_error_deg','abs_roll_error_deg','abs_pitch_error_deg','rotation_error_deg','inlier_rmse_1m','overlap_1m']
        metric_cols=[c for c in metrics if c in valid]
        valid.groupby(['stage','method'])[metric_cols].quantile([.25,.5,.75,.9]).to_csv(T/f'{name}_quantiles.csv')
if __name__=='__main__':main()
