import numpy as np
from scipy.spatial import cKDTree


def sample_points(points, count, seed):
    if not len(points):
        raise ValueError("Cannot sample an empty point cloud")
    rng = np.random.default_rng(seed)
    ids = np.sort(rng.choice(len(points), min(count, len(points)), replace=False))
    return points[ids], ids


def voxel_centroids(points, size):
    if size <= 0 or not np.isfinite(points).all() or not len(points):
        raise ValueError("Voxelization requires finite points and positive size")
    keys, inverse, counts = np.unique(
        np.floor(points / size).astype(np.int64), axis=0,
        return_inverse=True, return_counts=True,
    )
    sums = np.column_stack([
        np.bincount(inverse, weights=points[:, j]) for j in range(3)
    ])
    return sums / counts[:, None], keys, counts


def distance_summary(distances):
    distances = np.asarray(distances)
    if not len(distances) or not np.isfinite(distances).all():
        raise ValueError("Distance summary requires nonempty finite measurements")
    out = {f"nn_{name}_m": float(value) for name, value in zip(
        ["p10", "median", "p90", "p95", "max"],
        np.quantile(distances, [.1, .5, .9, .95, 1]), strict=True,
    )}
    for radius in (.25, .5, 1, 2, 5):
        out[f"nn_fraction_within_{radius:g}m"] = float(np.mean(distances <= radius))
    return out


def nearest(points, tree):
    return tree.query(points, workers=2)[0]


def point_plane_diagnostics(query, reference, tree, count=500):
    points = query[:count]
    distances, neighbors = tree.query(points, k=12, workers=2)
    patches = reference[neighbors]
    centered = patches - patches.mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", centered, centered) / 12
    values, vectors = np.linalg.eigh(covariance)
    good = ((distances[:, 0] <= 2) & (distances[:, -1] <= 3)
            & (values[:, 1] > .01)
            & (values[:, 0] / np.maximum(values.sum(axis=1), 1e-12) < .02))
    residual = np.abs(np.einsum(
        "ni,ni->n", points - patches[:, 0], vectors[:, :, 0]
    ))
    return {
        "plane_queries": len(points), "plane_supported": int(good.sum()),
        "plane_abs_median_m": float(np.median(residual[good])) if good.any() else None,
        "plane_abs_p90_m": float(np.quantile(residual[good], .9)) if good.any() else None,
        "interpretation": "local surface residual, not independent pose error",
    }


def tree(points):
    return cKDTree(points, compact_nodes=True, balanced_tree=True)
