"""Retain examples selected by fixed order, with all measured alternatives and references."""
from common import *
import pandas as pd
T=ROOT/'tables'
def main():
    frame=pd.read_csv(T/'global_decisions.csv',dtype={'scan':str})
    main=frame[frame.stage=='primary']
    gates=main[main.method=='geo_plus'].set_index('scan')
    fpfh=main[main.method=='fpfh_plus'].set_index('scan')
    by_scan={row['scan']:row for row in read_json(ROOT/'sites.json')['sites']}
    examples=[];seen=set()
    for scan in by_scan:
        geo=gates.loc[scan]; fp=fpfh.loc[scan]
        if not geo.eligible:category='excluded_reference'
        elif not geo.accepted:category='rejected_geo'
        elif not geo.success:category='returned_incorrect_geo'
        elif not fp.success:category='geo_only_success'
        else:category='both_succeed'
        if category in seen:continue
        seen.add(category)
        alternatives=main[main.scan==scan][['method','eligible','accepted','success','translation_error_m','yaw_error_deg','overlap_1m','status']].to_json(orient='records')
        evidence=read_json(ROOT/'global/primary'/scan/'geo_plus/decision.json')['result'].get('quality',{})
        examples.append(dict(scan=scan,category=category,reference_overlap=float(geo.georef_overlap),reference_flags=None if pd.isna(geo.ref_flags) else geo.ref_flags,
            acceptance=evidence.get('status'),margin=evidence.get('relative_distinct_mode_margin'),mode_count=len(evidence.get('modes',[])),
            methods=__import__('json').loads(alternatives)))
    write_json(ROOT/'failure_examples.json',dict(policy='first frozen rank per observed category',cases=examples))
if __name__=='__main__':main()
