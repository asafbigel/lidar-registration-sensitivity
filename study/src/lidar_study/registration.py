from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import small_gicp

from .config import Config, LocalConfig
from .geometry import validate_transform
from .storage import read_json, write_json

LOCAL_TYPES = {"icp": "ICP", "plane_icp": "PLANE_ICP", "gicp": "GICP", "vgicp": "VGICP"}
NDT_METHOD = "ndt"
ALL_LOCAL_TYPES = {**LOCAL_TYPES, NDT_METHOD: "PCL_NDT"}


class RegistrationFailure(RuntimeError):
    """A recorded algorithm/inference failure, never a substitute identity result."""

    def __init__(self, message, category="algorithm_failure"):
        super().__init__(message)
        self.category = category


@dataclass
class Result:
    transform: np.ndarray
    runtime_s: float
    converged: bool | None
    inliers: int
    iterations: int | None = None
    hessian_condition: float | None = None
    preprocessing_s: float = 0.0
    details: dict = field(default_factory=dict)


class LocalRegistration:
    def __init__(self, source: np.ndarray, target: np.ndarray, config: LocalConfig, voxel: float):
        start = time.perf_counter()
        self.config = config
        self._ndt_inputs = (source,target)
        self._ndt = None
        self.source, self.target = small_gicp.PointCloud(source), small_gicp.PointCloud(target)
        self.target_tree = small_gicp.KdTree(self.target, num_threads=config.threads)
        source_tree = small_gicp.KdTree(self.source, num_threads=config.threads)
        for points, tree in ((self.source, source_tree), (self.target, self.target_tree)):
            small_gicp.estimate_normals_covariances(
                points, tree, num_neighbors=config.neighbors, num_threads=config.threads
            )
        self.voxel = voxel
        self.voxelmap = None
        self.voxel_map_build_s = 0.0
        self.preprocessing_s = time.perf_counter() - start

    def align(self, method: str, initial: np.ndarray) -> Result:
        validate_transform(initial)
        if method == NDT_METHOD:
            from .ndt import PCLNDT
            if self._ndt is None:
                self._ndt = PCLNDT(*self._ndt_inputs,self.config)
            return self._ndt.align(initial)
        if method not in LOCAL_TYPES:
            raise ValueError(f"Unknown local method: {method}")
        start = time.perf_counter()
        built_map = method == "vgicp" and self.voxelmap is None
        kwargs = {
            "init_T_target_source": initial,
            "max_correspondence_distance": self.config.max_correspondence_distance_m,
            "num_threads": self.config.threads,
            "max_iterations": self.config.max_iterations,
        }
        if method == "vgicp":
            if self.voxelmap is None:
                map_start = time.perf_counter()
                self.voxelmap = small_gicp.GaussianVoxelMap(self.voxel)
                self.voxelmap.insert(self.target)
                self.voxel_map_build_s = time.perf_counter() - map_start
            result = small_gicp.align(self.voxelmap, self.source, **kwargs)
        else:
            result = small_gicp.align(
                self.target,
                self.source,
                self.target_tree,
                registration_type=LOCAL_TYPES[method],
                **kwargs,
            )
        runtime = time.perf_counter() - start
        try:
            transform = validate_transform(result.T_target_source)
        except ValueError as error:
            raise RegistrationFailure(f"{method} returned invalid SE(3): {error}") from error
        hessian = np.asarray(result.H)
        condition = float(np.linalg.cond(hessian)) if np.isfinite(hessian).all() else float("inf")
        return Result(
            transform,
            runtime,
            bool(result.converged),
            int(result.num_inliers),
            int(result.iterations),
            condition if np.isfinite(condition) else None,
            details={
                "voxel_map_build_s": self.voxel_map_build_s if method == "vgicp" else 0.0,
                "voxel_map_build_in_this_call": built_map,
                "stopping_translation_m": 0.001,
                "stopping_rotation_deg": 0.1,
                "stopping_source": "small_gicp 1.0.0 fixed defaults; not configurable in Python",
            },
        )


def fpfh_registration(source: np.ndarray, target: np.ndarray, config: Config, seed: int) -> Result:
    import open3d as o3d

    start = time.perf_counter()
    o3d.utility.random.seed(seed % (2**31 - 1))
    settings, voxel = config.fpfh, config.voxel_size_m
    clouds, features = [], []
    for points in (source, target):
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        cloud.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(
                radius=settings.normal_radius_factor * voxel, max_nn=30
            )
        )
        # A common, deterministic upward hemisphere; no hidden sensor/target pose.
        cloud.orient_normals_to_align_with_direction(np.array([0.0, 0.0, 1.0]))
        features.append(
            o3d.pipelines.registration.compute_fpfh_feature(
                cloud,
                o3d.geometry.KDTreeSearchParamHybrid(
                    radius=settings.feature_radius_factor * voxel, max_nn=100
                ),
            )
        )
        clouds.append(cloud)
    preprocessing_s = time.perf_counter() - start
    distance = settings.correspondence_factor * voxel
    start = time.perf_counter()
    reg = o3d.pipelines.registration
    result = reg.registration_ransac_based_on_feature_matching(
        clouds[0],
        clouds[1],
        features[0],
        features[1],
        True,
        distance,
        reg.TransformationEstimationPointToPoint(False),
        3,
        [
            reg.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            reg.CorrespondenceCheckerBasedOnDistance(distance),
        ],
        reg.RANSACConvergenceCriteria(settings.max_iterations, settings.confidence),
    )
    runtime = time.perf_counter() - start
    if len(result.correspondence_set) < 3:
        raise RegistrationFailure(
            "FPFH/RANSAC found fewer than three correspondences", "no_solution"
        )
    return Result(
        validate_transform(result.transformation),
        runtime,
        None,
        len(result.correspondence_set),
        preprocessing_s=preprocessing_s,
        details={"open3d_fitness": result.fitness, "open3d_inlier_rmse": result.inlier_rmse},
    )


def learned_registration(pair_path: Path, config: Config, seed: int, workdir: Path) -> Result:
    settings = config.learned
    for path in (settings.repository, settings.checkpoint, settings.python):
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Missing learned dependency {path}; run scripts/setup_learned.sh"
            )
    worker = Path(__file__).with_name("learned_worker.py")
    workdir.mkdir(parents=True, exist_ok=True)
    response_path = workdir / "prediction.json"
    request = {
        "repository": str(Path(settings.repository).resolve()),
        "checkpoint": str(Path(settings.checkpoint).resolve()),
        "pair": str(pair_path.resolve()),
        "output": str(response_path.resolve()),
        "point_limit": settings.point_limit,
        "attention_chunk_size": settings.attention_chunk_size,
        "deterministic": settings.deterministic,
        "neighbor_limits": settings.neighbor_limits,
        "seed": seed,
    }
    request_path = workdir / "request.json"
    write_json(request_path, request)
    start = time.perf_counter()
    env = dict(
        os.environ, OMP_NUM_THREADS=str(config.local.threads), CUBLAS_WORKSPACE_CONFIG=":4096:8"
    )
    try:
        process = subprocess.run(
            [str(Path(settings.python).absolute()), str(worker), str(request_path.resolve())],
            capture_output=True,
            text=True,
            env=env,
            timeout=settings.timeout_s,
        )
    except subprocess.TimeoutExpired as error:
        (workdir / "worker.log").write_text(f"Inference timed out after {settings.timeout_s}s\n")
        raise RegistrationFailure(
            f"GeoTransformer timed out after {settings.timeout_s}s", "technical_error"
        ) from error
    wall_s = time.perf_counter() - start
    (workdir / "worker.log").write_text(process.stdout + process.stderr)
    if process.returncode:
        raise RegistrationFailure(
            f"GeoTransformer exited {process.returncode}; see {workdir / 'worker.log'}",
            "technical_error",
        )
    prediction = read_json(response_path)
    if prediction["correspondences"] < 3:
        raise RegistrationFailure(
            "GeoTransformer found fewer than three correspondences", "no_solution"
        )
    return Result(
        validate_transform(prediction["transform"]),
        wall_s,
        None,
        prediction["correspondences"],
        details=prediction,
    )
