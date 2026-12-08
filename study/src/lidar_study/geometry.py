from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

Points = NDArray[np.float64]


def validate_transform(matrix) -> Points:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Transform must be a finite 4x4 matrix")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("Invalid homogeneous transform")
    rot = matrix[:3, :3]
    if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-4) or not np.isclose(
        np.linalg.det(rot), 1, atol=1e-4
    ):
        raise ValueError("Transform is not a proper rigid rotation")
    return matrix


def transform_points(points: Points, matrix: Points) -> Points:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def rigid_transform(translation=(0, 0, 0), yaw_deg: float = 0) -> Points:
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
    matrix[:3, 3] = translation
    return matrix


def world_transform(matrix: Points, origin: Points) -> Points:
    shift = rigid_transform(origin)
    return shift @ matrix @ np.linalg.inv(shift)


def residual(reference: Points, correction: Points, perturbation: Points) -> Points:
    return np.linalg.inv(reference) @ correction @ perturbation


def pose_errors(matrix: Points) -> dict:
    validate_transform(matrix)
    rot = matrix[:3, :3]
    # ZYX decomposition without Euler gimbal-lock warnings.
    yaw = np.degrees(np.arctan2(rot[1, 0], rot[0, 0]))
    pitch = np.degrees(np.arctan2(-rot[2, 0], np.hypot(rot[0, 0], rot[1, 0])))
    roll = np.degrees(np.arctan2(rot[2, 1], rot[2, 2]))
    distance = float(np.linalg.norm(matrix[:3, 3]))
    return {
        "translation_error_m": distance,
        "x_error_m": float(matrix[0, 3]),
        "y_error_m": float(matrix[1, 3]),
        "z_error_m": float(matrix[2, 3]),
        "yaw_error_deg": float(yaw),
        "pitch_error_deg": float(pitch),
        "roll_error_deg": float(roll),
        "rotation_error_deg": float(np.degrees(Rotation.from_matrix(rot).magnitude())),
        "success_1m_5deg": bool(distance < 1.0 and abs(yaw) < 5.0),
        "success_2m_10deg": bool(distance < 2.0 and abs(yaw) < 10.0),
    }


def fit_metrics(source: Points, target_tree: cKDTree, thresholds=(0.5, 1.0, 2.0)) -> dict:
    if not len(source):
        raise ValueError("Cannot measure an empty source")
    distances, _ = target_tree.query(source, workers=1)
    inliers = distances <= 1.0
    metrics = {
        "nn_median_m": float(np.median(distances)),
        "nn_p95_m": float(np.quantile(distances, 0.95)),
        "nn_rmse_m": float(np.sqrt(np.mean(distances**2))),
        "inlier_rmse_1m": float(np.sqrt(np.mean(distances[inliers] ** 2)))
        if inliers.any()
        else None,
        "overlap_1m": float(inliers.mean()),
    }
    for tau in thresholds:
        metrics[f"overlap_{tau:g}m"] = float(np.mean(distances <= tau))
    return metrics


@dataclass(frozen=True)
class Perturbation:
    id: str
    translation_m: float
    yaw_deg: float
    direction: int
    matrix: Points


def perturbations(translations, yaws, directions: int, seed: int) -> list[Perturbation]:
    """Horizontal translation directions and random yaw signs; no duplicate SE(3)."""
    rng = np.random.default_rng(seed)
    angles = rng.uniform(-np.pi, np.pi, directions)
    signs = rng.choice([-1, 1], directions)
    trials, seen = [], set()
    for translation in translations:
        for yaw in yaws:
            for index in range(directions):
                delta = translation * np.array([np.cos(angles[index]), np.sin(angles[index]), 0])
                matrix = rigid_transform(delta, float(yaw * signs[index]))
                key = tuple(np.round(matrix, 10).flat)
                if key in seen:
                    continue
                seen.add(key)
                trials.append(
                    Perturbation(
                        f"t{translation:g}_y{yaw:g}_d{index}",
                        float(translation),
                        float(yaw),
                        index,
                        matrix,
                    )
                )
    return trials


class VoxelAccumulator:
    """Streaming, count-weighted centroids on one fixed grid; never average averages."""

    def __init__(self, size: float):
        if not np.isfinite(size) or size <= 0:
            raise ValueError("Voxel size must be positive")
        self.size = size
        self.keys = np.empty((0, 3), dtype=np.int64)
        self.sums = np.empty((0, 3), dtype=np.float64)
        self.counts = np.empty(0, dtype=np.int64)

    def add(self, points: Points):
        if not len(points):
            return
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Voxel input must be finite Nx3 points")
        keys, inverse, counts = np.unique(
            np.floor(points / self.size).astype(np.int64),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        sums = np.column_stack(
            [
                np.bincount(inverse, weights=points[:, axis], minlength=len(keys))
                for axis in range(3)
            ]
        )
        all_keys = np.concatenate([self.keys, keys])
        all_sums = np.concatenate([self.sums, sums])
        all_counts = np.concatenate([self.counts, counts])
        self.keys, inverse = np.unique(all_keys, axis=0, return_inverse=True)
        self.sums = np.column_stack(
            [np.bincount(inverse, weights=all_sums[:, axis]) for axis in range(3)]
        )
        self.counts = np.bincount(inverse, weights=all_counts).astype(np.int64)

    def points(self) -> Points:
        if not len(self.counts):
            raise ValueError("No points survived preprocessing")
        return self.sums / self.counts[:, None]


def voxel_downsample(points: Points, size: float) -> Points:
    voxels = VoxelAccumulator(size)
    voxels.add(points)
    return voxels.points()
