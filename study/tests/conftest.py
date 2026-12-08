from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from lidar_study.config import Config, LocalConfig


def write_ply(path: Path, points):
    path.parent.mkdir(parents=True, exist_ok=True)
    vertices = np.empty(len(points), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    for axis, key in enumerate(("x", "y", "z")):
        vertices[key] = points[:, axis]
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(path))


@pytest.fixture
def dataset_config(tmp_path):
    rng = np.random.default_rng(23)
    root = tmp_path / "data"
    aerial = rng.uniform([-20, -15, -3], [50, 15, 3], (4000, 3))
    write_ply(root / "ALIGNED_AERIAL/AERIAL_ALIGNED.ply", aerial)
    for index in range(6):
        scan_id = f"{index + 11:05d}"
        center = np.array([5.0 * index, 0, 0])
        for sensor, offset in ((1, 0.35), (2, -0.35)):
            path = root / "LIDAR_SCANS" / f"laserscanner{sensor}" / f"{scan_id}.pcd"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                f"VERSION 0.7\nFIELDS x y z\nVIEWPOINT {center[0]} {offset} 0 1 0 0 0\n"
                "POINTS 200\nDATA binary\n"
            )
        points = aerial[np.linalg.norm(aerial - center, axis=1) < 15]
        write_ply(root / "LIDAR_SCANS/fused_scans" / f"{scan_id}.ply", points)
    return Config(
        dataset=str(root),
        output=str(tmp_path / "output"),
        locations=2,
        submap_length_m=10,
        crop_radius_m=20,
        voxel_size_m=0.5,
        min_points=20,
        scan_spacing_m=1,
        max_route_jump_m=10,
        translation_m=[0, 1],
        yaw_deg=[0, 2],
        directions=1,
        arms=["icp", "plane_icp", "gicp"],
        local=LocalConfig(neighbors=5, threads=1),
    ).validate()
