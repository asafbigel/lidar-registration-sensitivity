"""Paired single-timestamp inputs for the approved proposal; reuse core geometry."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .config import Config
from .data import read_pcd_header, read_ply
from .geometry import VoxelAccumulator, fit_metrics, voxel_downsample
from .storage import digest, file_hash, read_json, write_json


def select_spatial_indices(xy, count, allowed=None):
    """Deterministic farthest-point coverage; never inspect registration results."""
    indices = np.arange(len(xy)) if allowed is None else np.flatnonzero(allowed)
    if len(indices) < count:
        raise ValueError("Insufficient candidate timestamps")
    points = np.asarray(xy)[indices]
    chosen = [int(np.argmin(np.linalg.norm(points - points.mean(axis=0), axis=1)))]
    distance = np.full(len(points), np.inf)
    while len(chosen) < count:
        distance = np.minimum(distance, np.linalg.norm(points - points[chosen[-1]], axis=1))
        distance[chosen] = -1
        chosen.append(int(np.argmax(distance)))
    return indices[chosen]


def shared_sample(points, limit, seed, scan_id, stream):
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(scan_id), stream]))
    indices = np.arange(len(points))
    if limit is not None and len(points) > limit:
        indices = np.sort(rng.choice(len(points), limit, replace=False))
    return points[indices], indices


def prepare_paired_scans(config: Config) -> list[dict]:
    import open3d as o3d

    if not config.selection_manifest:
        raise ValueError("Paired scans require an explicit frozen selection manifest")
    selection_path = Path(config.selection_manifest)
    selection = read_json(selection_path)
    if selection.get("state") != "frozen":
        raise ValueError("Selection manifest is not frozen")
    chosen = selection["locations"]
    if len(chosen) != config.locations:
        raise ValueError("Location count differs from frozen manifest")
    root, output = Path(config.dataset), Path(config.output)
    aerial_path = root / "ALIGNED_AERIAL/AERIAL_ALIGNED.ply"
    signature = digest(
        {
            "config": config.as_dict(),
            "selection": file_hash(selection_path),
            "code": file_hash(Path(__file__)),
        }
    )
    manifest_path = output / "pairs.json"
    if manifest_path.exists():
        saved = read_json(manifest_path)
        if saved["signature"] != signature:
            raise ValueError("Preparation changed; use new output")
        if file_hash(aerial_path) != saved["aerial_sha256"]:
            raise ValueError("Aerial data changed")
        for pair in saved["pairs"]:
            if file_hash(output / pair["file"]) != pair["sha256"]:
                raise ValueError("Cached paired input changed")
            for raw_path, expected in pair["source_sha256"].items():
                if file_hash(Path(raw_path)) != expected:
                    raise ValueError("Source data changed")
        return saved["pairs"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "pairs").mkdir(exist_ok=True)
    started = time.perf_counter()
    aerial = read_ply(aerial_path)
    tree = cKDTree(aerial[:, :2])
    aerial_hash = file_hash(aerial_path)
    shared_s = time.perf_counter() - started
    pairs = []
    for index, location in enumerate(chosen):
        started = time.perf_counter()
        scan_id = location["scan_id"]
        record_path = output / "preparation_records" / f"location_{index:03d}.json"
        if record_path.exists():
            existing = read_json(record_path)
            if (
                existing.get("preparation_signature") != signature
                or existing.get("aerial_sha256") != aerial_hash
            ):
                raise ValueError("Interrupted preparation configuration/data changed")
            if file_hash(output / existing["file"]) != existing["sha256"]:
                raise ValueError("Interrupted preparation cache changed")
            for raw_path, expected in existing["source_sha256"].items():
                if file_hash(Path(raw_path)) != expected:
                    raise ValueError("Source data changed")
            pairs.append(existing)
            continue
        paths = [
            root / "LIDAR_SCANS" / sensor / f"{scan_id}.pcd"
            for sensor in ("laserscanner1", "laserscanner2")
        ]
        headers = [read_pcd_header(path) for path in paths]
        sensor_origins = np.array([h["VIEWPOINT"][:3] for h in headers], dtype=float)
        origin = sensor_origins.mean(axis=0)
        np.testing.assert_allclose(origin, location["origin"], atol=1e-8, rtol=0)
        voxels = VoxelAccumulator(config.voxel_size_m)
        raw_count, retained = 0, 0
        hashes = {}
        for path, header, sensor_origin in zip(paths, headers, sensor_origins, strict=True):
            hashes[str(path)] = file_hash(path)
            if hashes[str(path)] != location["source_sha256"][str(path)]:
                raise ValueError("Input changed since location freeze")
            points = np.asarray(o3d.io.read_point_cloud(str(path)).points)
            if len(points) != int(header["POINTS"][0]):
                raise ValueError(f"PCD payload/count mismatch: {path}")
            raw_count += len(points)
            finite = np.isfinite(points).all(axis=1)
            keep = finite & (
                np.linalg.norm(points - sensor_origin, axis=1) <= config.max_sensor_range_m
            )
            retained += int(keep.sum())
            voxels.add(points[keep] - origin)
        source_full = voxels.points()
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, int(scan_id), 102]))
        angle = rng.uniform(-np.pi, np.pi)
        shift = config.prior_error_m * np.array([np.cos(angle), np.sin(angle), 0.0])
        crop_center = origin + shift
        target_indices = np.sort(tree.query_ball_point(crop_center[:2], config.crop_radius_m))
        target_full = voxel_downsample(aerial[target_indices] - origin, config.voxel_size_m)
        source, source_indices = shared_sample(
            source_full, config.shared_point_limit, config.seed, scan_id, 100
        )
        target, sampled_target_indices = shared_sample(
            target_full, config.shared_point_limit, config.seed, scan_id, 101
        )
        if min(len(source), len(target)) < config.min_points:
            raise ValueError(f"Insufficient prepared points at {scan_id}; do not replace the site")
        file = f"pairs/location_{index:03d}.npz"
        np.savez_compressed(
            output / file,
            source=source,
            target=target,
            origin=origin,
            source_sample_indices=source_indices,
            target_sample_indices=sampled_target_indices,
            raw_target_indices=target_indices,
        )
        pair = {
            "preparation_signature": signature,
            "aerial_sha256": aerial_hash,
            "location": f"location_{index:03d}",
            "file": file,
            "sha256": file_hash(output / file),
            "source_unit": "paired_single_timestamp",
            "scan_ids": [scan_id],
            "middle_scan_id": scan_id,
            "route_start_id": scan_id,
            "route_end_id": scan_id,
            "route_length_m": 0.0,
            "sensor_names": ["laserscanner1", "laserscanner2"],
            "source_sha256": hashes,
            "sensor_origins": sensor_origins,
            "source_raw_points": raw_count,
            "source_range_filtered_points": retained,
            "source_voxel_points_before_cap": len(source_full),
            "target_voxel_points_before_cap": len(target_full),
            "source_points": len(source),
            "target_points": len(target),
            "origin": origin,
            "crop_center": crop_center,
            "prior_shift_m": shift,
            "crop_radius_m": config.crop_radius_m,
            "voxel_size_m": config.voxel_size_m,
            "shared_point_limit": config.shared_point_limit,
            "source_bounds_min": source.min(axis=0),
            "source_bounds_max": source.max(axis=0),
            "target_bounds_min": target.min(axis=0),
            "target_bounds_max": target.max(axis=0),
            "preprocessing_s": time.perf_counter() - started,
            "aerial_setup_s_shared": shared_s,
            "reference_fit": fit_metrics(source, cKDTree(target), config.overlap_thresholds_m),
        }
        write_json(output / "preparation_records" / f"location_{index:03d}.json", pair)
        pairs.append(pair)
        print(
            f"prepared {index + 1}/{len(chosen)} scan={scan_id} points={len(source)}/{len(target)}",
            flush=True,
        )
    write_json(
        manifest_path,
        {
            "signature": signature,
            "config": config.as_dict(),
            "selection_sha256": file_hash(selection_path),
            "aerial_sha256": aerial_hash,
            "pairs": pairs,
        },
    )
    return read_json(manifest_path)["pairs"]
