import numpy as np
import pytest
from scipy.spatial import cKDTree

from lidar_study.geometry import (
    VoxelAccumulator,
    fit_metrics,
    perturbations,
    pose_errors,
    residual,
    rigid_transform,
    transform_points,
    validate_transform,
    world_transform,
)


def test_noncommuting_residual_recovers_reference():
    t0 = rigid_transform([0.2, -0.3, 0.4], 3)
    delta = rigid_transform([5, 2, 0], 20)
    correction = t0 @ np.linalg.inv(delta)
    np.testing.assert_allclose(residual(t0, correction, delta), np.eye(4), atol=1e-12)
    assert not np.allclose(residual(t0, delta, correction), np.eye(4))


def test_centered_transform_and_world_transform_agree():
    rng = np.random.default_rng(2)
    points, origin = rng.normal(size=(50, 3)), np.array([123, -234, 11])
    transform = rigid_transform([1, 2, 3], 15)
    np.testing.assert_allclose(
        transform_points(points - origin, transform) + origin,
        transform_points(points, world_transform(transform, origin)),
        atol=1e-12,
    )


def test_perturbations_reproducible_unique_and_exact_magnitudes():
    args = ([0, 1, 2, 5, 10], [0, 2, 5, 10, 20], 3, 44)
    first, second = perturbations(*args), perturbations(*args)
    assert 61 < len(first) < 75
    assert len({tuple(np.round(t.matrix, 10).flat) for t in first}) == len(first)
    assert sum(np.array_equal(t.matrix, np.eye(4)) for t in first) == 1
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a.matrix, b.matrix)
        assert np.linalg.norm(a.matrix[:3, 3]) == pytest.approx(a.translation_m)
        assert abs(pose_errors(a.matrix)["yaw_error_deg"]) == pytest.approx(a.yaw_deg)


def test_voxel_centroids_are_weighted_and_chunk_invariant():
    points = np.array([[0.1, 0, 0], [0.2, 0, 0], [0.9, 0, 0], [1.5, 0, 0]])
    batch, stream = VoxelAccumulator(1), VoxelAccumulator(1)
    batch.add(points)
    stream.add(points[:1])
    stream.add(points[1:])
    np.testing.assert_allclose(batch.points(), stream.points())
    np.testing.assert_allclose(stream.points(), [[0.4, 0, 0], [1.5, 0, 0]])


def test_overlap_is_directional_and_failure_is_not_good_fit():
    fit = fit_metrics(np.array([[0, 0, 0], [2, 0, 0], [20, 0, 0]]), cKDTree([[0, 0, 0]]))
    assert fit["overlap_1m"] == pytest.approx(1 / 3)
    assert fit["overlap_2m"] == pytest.approx(2 / 3)
    assert fit["inlier_rmse_1m"] == 0
    no_fit = fit_metrics(np.array([[10, 0, 0]]), cKDTree([[0, 0, 0]]))
    assert no_fit["inlier_rmse_1m"] is None
    assert no_fit["overlap_1m"] == 0


def test_pose_thresholds_and_invalid_transform():
    assert pose_errors(rigid_transform([0.99, 0, 0], 4.99))["success_1m_5deg"]
    assert not pose_errors(rigid_transform([1, 0, 0]))["success_1m_5deg"]
    assert not pose_errors(rigid_transform([0, 0, 0], 5.01))["success_1m_5deg"]
    reflected = np.eye(4)
    reflected[0, 0] = -1
    with pytest.raises(ValueError, match="proper rigid"):
        validate_transform(reflected)
