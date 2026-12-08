from common import *
import open3d as o3d
from lidar_study.data import read_ply
from scipy.spatial import cKDTree
def main():
    whole=read_ply(DATA/'ALIGNED_AERIAL/AERIAL_ALIGNED.ply');rows=[]
    for slot in read_json(ROOT/'schedule.json'):
        scan=slot['scan'];raw=[]
        for sensor in (1,2):
            x=np.asarray(o3d.io.read_point_cloud(str(pcd(scan,sensor))).points)
            raw.append(x[np.isfinite(x).all(1)])
        stree=cKDTree(np.concatenate(raw))
        for stage in dict.fromkeys(pair_stage(stage) for stage in slot['stages']):
            meta=read_json(ROOT/'labels'/stage/f'{scan}.json')
            G=np.array(meta['G']);origin=np.array(meta['origin'])
            with np.load(ROOT/'inputs'/stage/f'{scan}.npz') as f:
                sw=f['source']@G[:3,:3].T+G[:3,3]+origin;tw=f['target']+origin
            # Independent reconstruction of XY crop from frozen earlier navigation only.
            prior=np.array(meta['prior'])
            mask=np.sum((whole[:,:2]-prior)**2,axis=1)<=80**2
            target=whole[mask];ttree=cKDTree(target)
            max_s=stree.query(sw)[0].max();max_t=ttree.query(tw)[0].max()
            tol=np.sqrt(3)*config(stage).voxel_size_m+1e-6
            assert max_s<tol and max_t<tol
            assert mask.sum()==meta['raw_count']
            rows.append(dict(scan=scan,stage=stage,max_source_distance_to_raw_m=max_s,max_target_distance_to_crop_m=max_t,
                upper_bound_m=tol,source_checked=len(sw),target_checked=len(tw)))
    write_json(ROOT/'frame_audit.json',dict(utc=stamp(),rows=rows))
if __name__=='__main__':main()
