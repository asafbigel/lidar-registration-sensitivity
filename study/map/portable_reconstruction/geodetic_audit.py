import argparse
import os
import datetime
import hashlib
import json
import resource
import time
from pathlib import Path

import laspy
import numpy as np
import pyproj
from pyproj.enums import TransformDirection

from .frames import apply, displacement_at, read_enu_to_ecef
from .geometry import voxel_centroids
from .io import DATA, ROOT, READS, output_path, read_bytes, read_cloud, read_json, source_file, write_json, xyz


def hash_stream(path):
    digest = hashlib.sha256()
    size = 0
    with source_file(path) as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
            size += len(block)
    READS[str(path)] = {"scope": "whole file", "sha256": digest.hexdigest(),
                       "bytes": size, "metadata_unchanged": True}


def run(out):
    start = time.perf_counter()
    base = Path(os.environ["LIDAR_RECONSTRUCTION_ASSETS"])
    air = base / "mls1tumcc3sec/air"
    original = base / "bavaria/als_targets/tum_mls_2016_full"
    info = read_json(original / "target_info.json")
    calibration = read_json(base / "dsm_targets/calibrated_z_from_train10/calibration_manifest.json")
    historical = read_json(base / "gicp_diagnostics/fullroute20/laserscanner1_d3/results.json")
    training = [r for r in historical if r["frame"] in calibration["training_frame_ids"]]
    if len(training) != len(calibration["training_frame_ids"]):
        raise ValueError("Historical calibration training records are incomplete")
    reconstructed_dz = []
    for row in training:
        origin = np.array([row[f"viewpoint_{axis}"] for axis in "xyz"])
        delta = displacement_at(np.asarray(row["matrix"]), origin)
        if not np.allclose(delta, [row[k] for k in ("dx", "dy", "dz")], atol=1e-6, rtol=0):
            raise ValueError("Historical sensor displacement does not match the stored matrix")
        reconstructed_dz.append(float(delta[2]))
    shift = -float(np.median(reconstructed_dz))
    if abs(shift - calibration["z_shift_m"]) > 1e-6:
        raise ValueError("Historical vertical calibration is not reproducible")

    enu = read_enu_to_ecef(base / "tum_mls_2016_full/readme.txt")
    grid = output_path(out / "de_bkg_gcg2016.tif")
    grid.write_bytes(read_bytes(air / "de_bkg_gcg2016.tif"))
    pyproj.datadir.append_data_dir(str(grid.parent))
    pyproj.network.set_network_enabled(False)
    to_geo = pyproj.Transformer.from_crs(25832, 4258, always_xy=True, allow_ballpark=False)
    to_ecef = pyproj.Transformer.from_crs(4978, 25832, always_xy=True, allow_ballpark=False)
    vertical = pyproj.Transformer.from_pipeline(
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad "
        f"+step +proj=vgridshift +grids={grid.name} +multiplier=1 "
        "+step +proj=unitconvert +xy_in=rad +xy_out=deg"
    )

    def convert(points):
        e, n, height = points.T
        lon, lat = to_geo.transform(e, n, errcheck=True)
        _, _, ellipsoid = vertical.transform(lon, lat, height, errcheck=True)
        ecef = np.column_stack(to_ecef.transform(
            e, n, ellipsoid, direction=TransformDirection.INVERSE, errcheck=True))
        return (ecef - enu[:3, 3]) @ enu[:3, :3], ellipsoid - height

    bounds = info["bounds_utm"]
    parts = []
    tiles = []
    for name in info["source_files"]:
        path = air / name
        selected = 0
        gps_min, gps_max = float("inf"), float("-inf")
        with source_file(path) as stream:
            with laspy.open(stream, closefd=False) as reader:
                h = reader.header
                crs = h.parse_crs()
                if crs is not None and crs.to_epsg() != 25832:
                    raise ValueError(f"Conflicting source CRS: {path}")
                tile = {"name": name, "header_points": int(h.point_count),
                        "crs_vlr": None if crs is None else crs.to_string(),
                        "creation_date": str(h.creation_date),
                        "gps_time_type": str(h.global_encoding.gps_time_type),
                        "scales": h.scales.tolist(), "offsets": h.offsets.tolist()}
                for chunk in reader.chunk_iterator(1_000_000):
                    e, n = np.asarray(chunk.x), np.asarray(chunk.y)
                    mask = ((e >= bounds[0]) & (n >= bounds[1])
                            & (e <= bounds[2]) & (n <= bounds[3]))
                    if not mask.any():
                        continue
                    points = np.column_stack((e[mask], n[mask], np.asarray(chunk.z)[mask]))
                    if not np.isfinite(points).all():
                        raise ValueError("Nonfinite raw ALS points")
                    centroids, keys, counts = voxel_centroids(points, .25)
                    parts.append((keys, centroids * counts[:, None], counts))
                    selected += len(points)
                    if "gps_time" not in chunk.point_format.dimension_names:
                        raise ValueError("GPS time not available for epoch verification")
                    gps = np.asarray(chunk.gps_time)[mask]
                    gps_min = min(gps_min, float(gps.min()))
                    gps_max = max(gps_max, float(gps.max()))
        tile.update(selected=selected, gps_min=gps_min, gps_max=gps_max)
        tiles.append(tile)
        hash_stream(path)
        print("Read raw ALS", name, "ROI points", selected, flush=True)
    keys, sums, counts = [np.concatenate([part[j] for part in parts]) for j in range(3)]
    del parts
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    del keys
    weights = np.bincount(inverse, weights=counts)
    utm = np.column_stack([np.bincount(inverse, weights=sums[:, j]) for j in range(3)])
    utm /= weights[:, None]
    selected_count = int(weights.sum())
    del inverse, sums, counts, weights
    if selected_count != info["raw_points"] or len(utm) != info["output_points"]:
        raise ValueError("Rebuilt raw or voxel count disagrees with provenance")
    rebuilt, geoid = convert(utm)
    uncalibrated = xyz(read_cloud(original / "target_fullroute_tum_local.ply")[0])
    canonical = xyz(read_cloud(DATA / "ALIGNED_AERIAL/AERIAL_ALIGNED.ply")[0])
    if rebuilt.shape != uncalibrated.shape or rebuilt.shape != canonical.shape:
        raise ValueError("Rebuilt and exported map dimensions disagree")
    uncalibrated_error = np.max(np.abs(rebuilt - uncalibrated), axis=0)
    predicted = rebuilt.copy()
    predicted[:, 2] += calibration["z_shift_m"]
    calibrated_error = np.max(np.abs(predicted - canonical), axis=0)
    if max(uncalibrated_error.max(), calibrated_error.max()) > 5e-5:
        raise ValueError("Rebuilt map differs beyond expected float32 serialization")
    sample = rebuilt[::1000]
    ecef = apply(sample, enu)
    e, n, ellipsoid = to_ecef.transform(*ecef.T, errcheck=True)
    lon, lat = to_geo.transform(e, n, errcheck=True)
    _, _, normal = vertical.transform(lon, lat, ellipsoid,
                                      direction=TransformDirection.INVERSE, errcheck=True)
    back, _ = convert(np.column_stack((e, n, normal)))
    gps_epoch = datetime.datetime(1980, 1, 6, tzinfo=datetime.timezone.utc)
    for tile in tiles:
        if tile["gps_time_type"] != "1":
            raise ValueError("Unexpected GPS encoding; do not infer an acquisition date")
        tile["utc_range_assuming_post2017_18s_leap_offset"] = [
            (gps_epoch + datetime.timedelta(seconds=tile[key] + 1_000_000_000 - 18)).isoformat()
            for key in ("gps_min", "gps_max")
        ]
    result = {
        "tiles": tiles, "raw_roi_points": selected_count, "voxel_points": len(rebuilt),
        "voxel_size_utm_m": .25, "all_points_rebuilt": True,
        "uncalibrated_max_axis_difference_m": uncalibrated_error.tolist(),
        "calibrated_max_axis_difference_m": calibrated_error.tolist(),
        "roundtrip_max_abs_m": float(np.max(np.abs(back - sample))),
        "sample_geoid_correction_min_max_m": [float(geoid.min()), float(geoid.max())],
        "calibration_reconstructed_from_original_result_matrices_m": shift,
        "calibration_training_ids": calibration["training_frame_ids"],
        "calibration_matrix_vs_recorded_sensor_displacements_verified": True,
        "input_horizontal_crs": "EPSG:25832 assumption, absent in raw LAZ VLR",
        "input_vertical_datum": "DHHN2016 assumption, NOT independently certified",
        "source_epoch": "2022 from raw selected GPS times, assuming valid encoding",
        "independent_absolute_truth": False,
        "registration_or_new_calibration_performed": False,
        "network_enabled": pyproj.network.is_network_enabled(),
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "seconds": time.perf_counter() - start,
    }
    write_json(out / "summary.json", result)
    write_json(out / "input_manifest.json", READS)
    print(json.dumps({k: v for k, v in result.items() if k != "tiles"}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Rebuild raw ALS conversion locally without re-fitting alignment")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/geodetic_v1")
    args = parser.parse_args()
    run(output_path(args.out / "summary.json").parent)


if __name__ == "__main__":
    main()
