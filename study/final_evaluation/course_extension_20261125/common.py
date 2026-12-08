from pathlib import Path
import os, sys
from datetime import datetime, timezone
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parents[1]
ORIG = Path(os.environ.get('LIDAR_RUNTIME', STUDY))
DATA = Path(os.environ.get('LIDAR_DATA', STUDY / 'datasets/TUM_ALIGNED_DATASET_PER_SCAN'))
PF = Path(os.environ.get('LIDAR_PF', STUDY / 'pf_workspace'))
PREVIOUS = STUDY / 'outputs/study_20_locations_20261102'
FINAL = next(STUDY.glob('final_evaluation/20261116T*/pipeline.py')).parent
sys.path.insert(0, str(STUDY / 'src'))
from lidar_study.storage import read_json, write_json, file_hash
from lidar_study.approved_study import configuration
from lidar_study.data import read_pcd_header

def config(stage='primary'):
    cfg = configuration(ROOT, ROOT/'sites.json', 32)
    cfg.voxel_size_m = 1. if stage=='voxel1' else .5
    cfg.shared_point_limit = 10000 if stage=='cap10k' else 20000
    cfg.local.max_correspondence_distance_m = {'gate1.5':1.5,'gate6':6.}.get(stage,3.)
    return cfg

def stamp():
    return datetime.now(timezone.utc).isoformat()

def pcd(scan,sensor):
    return DATA/'LIDAR_SCANS'/f'laserscanner{sensor}'/f'{scan}.pcd'

def viewpoint(path):
    v=np.array(read_pcd_header(path)['VIEWPOINT'],float)
    pose=np.eye(4)
    pose[:3,:3]=Rotation.from_quat(v[[4,5,6,3]]).as_matrix()
    pose[:3,3]=v[:3]
    return pose

def pair_stage(stage):
    return 'primary' if stage.startswith('gate') else stage
