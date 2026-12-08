from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from plyfile import PlyData
from scipy.spatial import cKDTree

from .config import Config
from .geometry import VoxelAccumulator, fit_metrics, voxel_downsample
from .storage import digest, file_hash, read_json, write_json

LOG = logging.getLogger(__name__)


def read_pcd_header(path: Path) -> dict:
    header = {}
    with path.open("rb") as stream:
        for _ in range(100):
            raw = stream.readline()
            if not raw:
                break
            line = raw.decode("ascii").strip()
            if not line or line.startswith("#"):
                continue
            key, *value = line.split()
            header[key] = value
            if key == "DATA":
                break
        else:
            raise ValueError(f"PCD header exceeds 100 lines: {path}")
    if not {"VIEWPOINT", "POINTS", "DATA", "FIELDS"} <= header.keys():
        raise ValueError(f"Missing required PCD metadata: {path}")
    pose = np.array(header["VIEWPOINT"], dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError(f"Invalid VIEWPOINT: {path}")
    if abs(np.linalg.norm(pose[3:]) - 1) > 0.01:
        raise ValueError(f"Non-unit VIEWPOINT quaternion: {path}")
    return header


def read_ply(path: Path) -> np.ndarray:
    vertices = PlyData.read(str(path), mmap="r")["vertex"].data
    if not {"x", "y", "z"} <= set(vertices.dtype.names or ()):
        raise ValueError(f"PLY has no XYZ coordinates: {path}")
    points = np.column_stack([vertices[key] for key in ("x", "y", "z")]).astype(np.float64)
    valid = np.isfinite(points).all(axis=1)
    if not valid.all():
        LOG.warning("Dropping %d nonfinite points from %s", (~valid).sum(), path)
    return points[valid]


def inventory(root: Path) -> tuple[list[str], str]:
    directories = [
        (root / "LIDAR_SCANS" / sensor, suffix)
        for sensor, suffix in (
            ("laserscanner1", ".pcd"),
            ("laserscanner2", ".pcd"),
            ("fused_scans", ".ply"),
        )
    ]
    signatures, id_sets = [], []
    for directory, suffix in directories:
        paths = sorted(directory.glob(f"*{suffix}"))
        if not paths:
            raise FileNotFoundError(f"No {suffix} scans in {directory}")
        id_sets.append({p.stem for p in paths})
        for path in paths:
            stat = path.stat()
            signatures.append((str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns))
    if not all(ids == id_sets[0] for ids in id_sets):
        raise ValueError("Sensor/fused scan IDs do not match exactly")
    aerial = root / "ALIGNED_AERIAL" / "AERIAL_ALIGNED.ply"
    signatures.append((str(aerial), file_hash(aerial)))
    return sorted(id_sets[0], key=int), digest(signatures)


def inspect_dataset(config: Config) -> tuple[pd.DataFrame, dict]:
    root, output = Path(config.dataset), Path(config.output)
    ids, fingerprint = inventory(root)
    inventory_path, trajectory_path = output / "dataset.json", output / "trajectory.csv"
    if inventory_path.exists() and trajectory_path.exists():
        cached = read_json(inventory_path)
        if cached["fingerprint"] == fingerprint:
            return pd.read_csv(trajectory_path, dtype={"scan_id": str}), cached
        raise ValueError("Dataset changed since indexing; use a new output directory")
    rows = []
    for scan_id in ids:
        positions, counts = [], []
        for sensor in (1, 2):
            header = read_pcd_header(
                root / "LIDAR_SCANS" / f"laserscanner{sensor}" / f"{scan_id}.pcd"
            )
            positions.append(np.array(header["VIEWPOINT"][:3], dtype=float))
            counts.append(int(header["POINTS"][0]))
        center = np.mean(positions, axis=0)
        rows.append(
            {
                "scan_id": scan_id,
                "x": center[0],
                "y": center[1],
                "z": center[2],
                "sensor_separation_m": np.linalg.norm(positions[0] - positions[1]),
                "sensor1_points": counts[0],
                "sensor2_points": counts[1],
            }
        )
    trajectory = pd.DataFrame(rows)
    aerial = read_ply(root / "ALIGNED_AERIAL" / "AERIAL_ALIGNED.ply")
    low, high = aerial.min(axis=0), aerial.max(axis=0)
    xyz = trajectory[["x", "y", "z"]].to_numpy()
    inside = ((xyz[:, :2] >= low[:2]) & (xyz[:, :2] <= high[:2])).all(axis=1)
    steps = np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1)
    metadata = {
        "dataset": str(root.resolve()),
        "fingerprint": fingerprint,
        "matched_scan_ids": len(ids),
        "aerial_points": len(aerial),
        "aerial_bounds_min": low,
        "aerial_bounds_max": high,
        "trajectory_bounds_min": xyz.min(axis=0),
        "trajectory_bounds_max": xyz.max(axis=0),
        "trajectory_fraction_inside_aerial_bbox": float(inside.mean()),
        "route_step_median_m": float(np.median(steps)),
        "route_step_max_m": float(steps.max()),
        "sensor_separation_median_m": float(trajectory.sensor_separation_m.median()),
        "sensor_separation_max_m": float(trajectory.sensor_separation_m.max()),
        "viewpoint_usage": "Sensor origins only; do not transform already georeferenced XYZ.",
        "coordinates": "Dataset-provided MLS local metric ENU; not survey-certified.",
        "aerial_source_crs": "EPSG:25832; GCG2016 height conversion (provider preparation)",
        "baked_in_z_adjustment_m": 0.9491179759106423,
        "additional_z_adjustment_applied_m": 0.0,
        "tiles": ["690_5335", "690_5336", "691_5335", "691_5336"],
        "mls_date": "2016-04-18",
        "als_date": "2022-02-27",
    }
    output.mkdir(parents=True, exist_ok=True)
    trajectory.to_csv(trajectory_path, index=False)
    write_json(inventory_path, metadata)
    return trajectory, metadata


def route_candidates(trajectory: pd.DataFrame, length: float, max_jump: float) -> list[dict]:
    xyz = trajectory[["x", "y", "z"]].to_numpy()
    steps = np.r_[0, np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1)]
    boundaries = np.r_[0, np.flatnonzero(steps > max_jump), len(xyz)]
    candidates = []
    for segment_start, segment_stop in zip(boundaries[:-1], boundaries[1:], strict=True):
        distances = np.r_[0, np.cumsum(steps[segment_start + 1 : segment_stop])]
        start = 0
        while start < len(distances):
            end = int(np.searchsorted(distances, distances[start] + length))
            if end >= len(distances):
                break
            middle = int(np.searchsorted(distances, (distances[start] + distances[end]) / 2))
            a, b, m = segment_start + start, segment_start + end, segment_start + middle
            candidates.append(
                {
                    "start": int(a),
                    "end": int(b),
                    "middle": int(m),
                    "center": xyz[m],
                    "length_m": float(distances[end] - distances[start]),
                }
            )
            start = end + 1
    return candidates


def select_locations(candidates: list[dict], count: int, low, high) -> list[dict]:
    # Selection is independent of registration success and measured overlap.
    eligible = [
        c
        for c in candidates
        if np.all(c["center"][:2] >= np.asarray(low)[:2])
        and np.all(c["center"][:2] <= np.asarray(high)[:2])
    ]
    if len(eligible) < count:
        raise ValueError(
            f"Only {len(eligible)} covered route segments available; requested {count}"
        )
    centers = np.array([c["center"][:2] for c in eligible])
    chosen = [int(np.argmin(np.linalg.norm(centers - centers.mean(axis=0), axis=1)))]
    distance = np.full(len(eligible), np.inf)
    while len(chosen) < count:
        distance = np.minimum(distance, np.linalg.norm(centers - centers[chosen[-1]], axis=1))
        distance[chosen] = -1
        chosen.append(int(np.argmax(distance)))
    return [eligible[index] for index in chosen]


def sample_scan_indices(
    trajectory: pd.DataFrame, start: int, end: int, spacing: float
) -> list[int]:
    xyz = trajectory.iloc[start : end + 1][["x", "y"]].to_numpy()
    cumulative = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    selected, previous = [start], 0.0
    for relative in range(1, len(xyz)):
        if cumulative[relative] - previous >= spacing:
            selected.append(start + relative)
            previous = cumulative[relative]
    if selected[-1] != end:
        selected.append(end)
    return selected


def prepare(config: Config) -> list[dict]:
    if config.source_unit == "paired_scan":
        from .approved_data import prepare_paired_scans

        return prepare_paired_scans(config)
    output = Path(config.output)
    trajectory, dataset = inspect_dataset(config)
    manifest_path = output / "pairs.json"
    signature = digest({"config": config.as_dict(), "dataset": dataset["fingerprint"]})
    if manifest_path.exists():
        existing = read_json(manifest_path)
        if existing["signature"] != signature:
            raise ValueError("Configuration changed; use a new output directory")
        for pair in existing["pairs"]:
            if file_hash(output / pair["file"]) != pair["sha256"]:
                raise ValueError(f"Prepared pair changed: {pair['file']}")
        return existing["pairs"]
    candidates = route_candidates(trajectory, config.submap_length_m, config.max_route_jump_m)
    selected = select_locations(
        candidates, config.locations, dataset["aerial_bounds_min"], dataset["aerial_bounds_max"]
    )
    start = time.perf_counter()
    aerial = read_ply(Path(config.dataset) / "ALIGNED_AERIAL" / "AERIAL_ALIGNED.ply")
    aerial_tree = cKDTree(aerial[:, :2])
    aerial_setup_s = time.perf_counter() - start
    (output / "pairs").mkdir(parents=True, exist_ok=True)
    pairs = []
    for location, candidate in enumerate(selected):
        start = time.perf_counter()
        middle_id = str(trajectory.iloc[candidate["middle"]].scan_id)
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, int(middle_id), 100]))
        angle = rng.uniform(-np.pi, np.pi)
        prior_shift = config.prior_error_m * np.array([np.cos(angle), np.sin(angle), 0])
        origin = candidate["center"]
        crop_center = origin + prior_shift
        target_indices = aerial_tree.query_ball_point(crop_center[:2], config.crop_radius_m)
        if len(target_indices) < config.min_points:
            raise ValueError(f"Location {location} has insufficient ALS coverage at its prior")
        target = voxel_downsample(aerial[target_indices] - origin, config.voxel_size_m)
        scans = sample_scan_indices(
            trajectory, candidate["start"], candidate["end"], config.scan_spacing_m
        )
        voxels, raw_count, retained_count = VoxelAccumulator(config.voxel_size_m), 0, 0
        scan_ids = []
        for index in scans:
            row = trajectory.iloc[index]
            scan_id = str(row.scan_id)
            scan_ids.append(scan_id)
            points = read_ply(
                Path(config.dataset) / "LIDAR_SCANS" / "fused_scans" / f"{scan_id}.ply"
            )
            raw_count += len(points)
            sensor_origin = np.array([row.x, row.y, row.z])
            points = points[
                np.linalg.norm(points - sensor_origin, axis=1) <= config.max_sensor_range_m
            ]
            retained_count += len(points)
            voxels.add(points - origin)
        source = voxels.points()
        if min(len(source), len(target)) < config.min_points:
            raise ValueError(f"Location {location} has insufficient downsampled points")
        preprocessing_s = time.perf_counter() - start
        pair_path = Path("pairs") / f"location_{location:03d}.npz"
        np.savez_compressed(output / pair_path, source=source, target=target, origin=origin)
        pair = {
            "location": f"location_{location:03d}",
            "file": str(pair_path),
            "sha256": file_hash(output / pair_path),
            "scan_ids": scan_ids,
            "route_start_id": str(trajectory.iloc[candidate["start"]].scan_id),
            "route_end_id": str(trajectory.iloc[candidate["end"]].scan_id),
            "middle_scan_id": middle_id,
            "route_length_m": candidate["length_m"],
            "source_raw_points": raw_count,
            "source_range_filtered_points": retained_count,
            "source_points": len(source),
            "target_points": len(target),
            "source_bounds_min": source.min(axis=0),
            "source_bounds_max": source.max(axis=0),
            "target_bounds_min": target.min(axis=0),
            "target_bounds_max": target.max(axis=0),
            "origin": origin,
            "crop_center": crop_center,
            "prior_shift_m": prior_shift,
            "crop_radius_m": config.crop_radius_m,
            "voxel_size_m": config.voxel_size_m,
            "preprocessing_s": preprocessing_s,
            "aerial_setup_s_shared": aerial_setup_s,
            "reference_fit": fit_metrics(source, cKDTree(target), config.overlap_thresholds_m),
        }
        pairs.append(pair)
        LOG.info(
            "%s: %d scans, %d MLS / %d ALS points, overlap %.3f",
            pair["location"],
            len(scans),
            len(source),
            len(target),
            pair["reference_fit"]["overlap_1m"],
        )
    write_json(
        manifest_path,
        {
            "signature": signature,
            "config": config.as_dict(),
            "candidate_segments": len(candidates),
            "pairs": pairs,
        },
    )
    return read_json(manifest_path)["pairs"]
