"""Benchmark constructor. Exports only two arrays to inference; labels have another path."""
from common import *
from lidar_study.data import read_ply
from lidar_study.geometry import transform_points,voxel_downsample
from lidar_study.approved_data import shared_sample
from scipy.spatial import cKDTree
import open3d as o3d
import time

def intrinsic_points(points,world_from_sensor1,level):
    return ((points-world_from_sensor1[:3,3])@world_from_sensor1[:3,:3])@level.T

def crop(aerial,tree,prior,radius):
    indices=np.sort(tree.query_ball_point(prior, radius))
    points=aerial[indices]
    origin=np.r_[prior,np.median(points[:,2])]
    return points-origin,origin,indices

def prepare(sites):
    cfg=config()
    t=time.perf_counter()
    aerial_file=DATA/'ALIGNED_AERIAL/AERIAL_ALIGNED.ply'
    aerial=read_ply(aerial_file)
    tree=cKDTree(aerial[:,:2])
    write_json(ROOT/'preparation/map.json',dict(sha256=file_hash(aerial_file),setup_s=time.perf_counter()-t))
    level=np.array(sites['sensor_to_level'])
    old_crops=[]
    for old in read_json(PREVIOUS/'primary/pairs.json')['pairs']:
        old_crops.append(np.sort(tree.query_ball_point(old['crop_center'][:2],80)))
    for site in sites['sites']:
        scan=site['scan']; start=time.perf_counter(); source=[]
        w=viewpoint(pcd(scan,1))
        for sensor in (1,2):
            path=pcd(scan,sensor)
            assert file_hash(path)==site['raw_sha256'][sensor-1]
            pts=np.asarray(o3d.io.read_point_cloud(str(path)).points)
            keep=np.isfinite(pts).all(axis=1)&(np.linalg.norm(pts-viewpoint(path)[:3,3],axis=1)<=cfg.max_sensor_range_m)
            source.append(intrinsic_points(pts[keep],w,level))
        source=np.concatenate(source)
        source_s=time.perf_counter()-start
        stages=['primary','voxel1','cap10k','prior10'] if site['rank']%4==1 else ['primary']
        for stage in stages:
            start=time.perf_counter()
            prior=np.array(site['prior'],float)
            if stage=='prior10':
                angle=np.random.default_rng(int(scan)+102).uniform(-np.pi,np.pi)
                prior+=10*np.array([np.cos(angle),np.sin(angle)])
            target,origin,idx=crop(aerial,tree,prior,cfg.crop_radius_m)
            cfg1=config(stage)
            arrays={}
            for name,p,stream in [('source',source,100),('target',target,101)]:
                v=voxel_downsample(p,cfg1.voxel_size_m)
                arrays[name],_=shared_sample(v,cfg1.shared_point_limit,cfg.seed,scan,stream)
                assert len(arrays[name])>=cfg.min_points
            G=w.copy(); G[:3,:3]=w[:3,:3]@level.T;G[:3,3]-=origin
            pair=ROOT/'inputs'/stage/f'{scan}.npz'
            pair.parent.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(pair,**arrays)
            prep_s=time.perf_counter()-start+source_s
            overlaps=[len(np.intersect1d(idx,prev,assume_unique=True))/len(idx) for prev in old_crops]
            write_json(ROOT/'labels'/stage/f'{scan}.json',dict(G=G,origin=origin,prior=prior,
                prior_error_xy_m=float(np.linalg.norm(prior-w[:2,3])),raw_count=len(idx),
                max_old_target_fraction=max(overlaps),target_fractions_by_old_site=overlaps,
                prep_s=prep_s,counts={n:len(a) for n,a in arrays.items()},sha256=file_hash(pair)))
            if stage=='primary':
                np.save(ROOT/'labels'/stage/f'{scan}_als_ids.npy',idx)
if __name__=='__main__': prepare(read_json(ROOT/'sites.json'))
