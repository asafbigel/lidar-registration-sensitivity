"""Build per-scan MLS and the aligned aerial PLY from verified public inputs."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import laspy
import numpy as np
import pyproj
from fetch_tum import GRID, PINS, SAMPLE, TILES, sha, verify
from portable_reconstruction.frames import read_enu_to_ecef, viewpoint
from portable_reconstruction.io import decode_pcd, xyz
from pyproj.enums import TransformDirection

BOUNDS = (690657.948316324, 5335749.697307216, 691257.948316324, 5336349.697307216)
DZ = 0.9491179759106423
SCANS = tuple(f"{i:05}" for i in range(4061, 4091))
COLORS = ((35, 120, 235), (35, 195, 105))
BLUE = (60, 120, 240)
MAP = "ALIGNED_AERIAL/AERIAL_ALIGNED.ply"


def write_ply(path, parts, colors, scan=None):
    """Use the historical packed little-endian layout, including sensor provenance."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["ply", "format binary_little_endian 1.0"]
    dtype = [(axis, "<f4") for axis in "xyz"]
    if scan is not None:
        lines.extend(
            [
                f"comment TUM-MLS-2016 matched scan ID {scan}; scanners 1 and 2",
                f"comment valid_sensor1_points {len(parts[0])}",
                f"comment valid_sensor2_points {len(parts[1])}",
                "comment Source XYZ already in MLS local ENU; no VIEWPOINT or ICP applied",
                "comment Exact concatenation of finite XYZ, no voxel downsampling",
                "comment scanner_id 1=blue (laserscanner1); 2=green (laserscanner2)",
            ]
        )
        dtype.extend([("intensity", "<f4"), ("sensor_id", "u1")])
    dtype.extend((c, "u1") for c in ("red", "green", "blue"))
    lines.append(f"element vertex {sum(map(len, parts))}")
    for field, kind in dtype:
        lines.append(f"property {'float' if kind == '<f4' else 'uchar'} {field}")
    with path.open("xb") as f:
        f.write(("\n".join(lines) + "\nend_header\n").encode("ascii"))
        for sensor, (points, color) in enumerate(zip(parts, colors, strict=True), 1):
            records = np.empty(len(points), dtype=dtype)
            for key, column in zip("xyz", points.T, strict=True):
                records[key] = column
            if scan is not None:
                records["intensity"] = np.nan  # Public PCD has rgb, no intensity field
                records["sensor_id"] = sensor
            records["red"], records["green"], records["blue"] = color
            records.tofile(f)


def decode(raw):
    data, header = decode_pcd(raw)
    return xyz(data, finite_only=True), viewpoint(header)


def extract(archive, out):
    scans = {}
    with ZipFile(archive) as z:
        (out / "readme.txt").write_bytes(z.read("readme.txt"))
        for scan in SCANS:
            parts, sensors = [], []
            for sensor in (1, 2):
                name = f"laserscanner{sensor}/{scan}.pcd"
                raw = z.read(name)
                path = out / "LIDAR_SCANS" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
                points, _ = decode(raw)
                parts.append(points)
                sensors.append(dict(finite=len(points), sha256=sha(path)))
            path = out / "LIDAR_SCANS/fused_scans" / f"{scan}.ply"
            write_ply(path, parts, COLORS, scan)
            scans[scan] = dict(sensors=sensors, fused_sha256=sha(path))
    return scans


def aggregate(keys, points, counts=None):
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    sums = np.column_stack([np.bincount(inverse, weights=v) for v in points.T])
    return unique, sums, np.bincount(inverse, weights=counts)


def map_centroids(root):
    xmin, ymin, xmax, ymax = BOUNDS
    parts, selected = [], {}
    for name in TILES:
        count = 0
        with laspy.open(root / name) as reader:
            crs = reader.header.parse_crs()
            if crs is not None and crs.to_epsg() != 25832:
                raise ValueError(f"Conflicting CRS for {name}")
            for chunk in reader.chunk_iterator(1_000_000):
                x, y = np.asarray(chunk.x), np.asarray(chunk.y)
                keep = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
                if not keep.any():
                    continue
                p = np.column_stack((x[keep], y[keep], np.asarray(chunk.z)[keep]))
                if not np.isfinite(p).all():
                    raise ValueError("Non-finite aerial input")
                count += len(p)
                parts.append(aggregate(np.floor(p / 0.25).astype(np.int32), p))
        selected[name] = count
        print(name, count, "in bounds", flush=True)
    keys, sums, counts = (np.concatenate(a) for a in zip(*parts, strict=False))
    del parts
    _, total, weights = aggregate(keys, sums, counts)
    if int(weights.sum()) != 7392357 or len(weights) != 6269529:
        raise ValueError("Unexpected ALS point or voxel count")
    return total / weights[:, None], selected


def to_local(points, grid, enu):
    pyproj.network.set_network_enabled(False)
    geo = pyproj.Transformer.from_crs(25832, 4258, always_xy=True, allow_ballpark=False)
    ecef = pyproj.Transformer.from_crs(4978, 25832, always_xy=True, allow_ballpark=False)
    vertical = pyproj.Transformer.from_pipeline(
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad "
        f'+step +proj=vgridshift +grids="{grid.resolve()}" +multiplier=1 '
        "+step +proj=unitconvert +xy_in=rad +xy_out=deg"
    )
    local = np.empty(points.shape, dtype=np.float32)
    for start in range(0, len(points), 1_000_000):
        sl = slice(start, start + 1_000_000)
        x, y, height = points[sl].T
        lon, lat = geo.transform(x, y, errcheck=True)
        h = vertical.transform(lon, lat, height, errcheck=True)[2]
        world = np.column_stack(
            ecef.transform(x, y, h, direction=TransformDirection.INVERSE, errcheck=True)
        )
        local[sl] = (world - enu[:3, 3]) @ enu[:3, :3]
    if not np.isfinite(local).all():
        raise ValueError("Non-finite local coordinates")
    return local


def build(inputs, out, sample_only):
    names = [SAMPLE] if sample_only else list(PINS)
    for name in names:
        verify(inputs / name, name)
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        inputs={name: PINS[name][1] for name in names}, scans=extract(inputs / SAMPLE, out)
    )
    print("Fused", len(manifest["scans"]), "pairs", flush=True)
    if not sample_only:
        enu = read_enu_to_ecef(out / "readme.txt")
        points, selected = map_centroids(inputs)
        local = to_local(points, inputs / GRID, enu)
        before = out / "AERIAL_LOCAL.ply"
        write_ply(before, [local], [BLUE])
        local[:, 2] = local[:, 2].astype(np.float64) + DZ
        write_ply(out / MAP, [local], [BLUE])
        manifest["aerial"] = dict(
            selected=selected,
            bounds_utm_m=BOUNDS,
            count=len(local),
            raw_local_sha256=sha(before),
            shift_z_m=DZ,
            aligned_sha256=sha(out / MAP),
        )
        print("Aligned aerial", manifest["aerial"], flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sample-only", action="store_true")
    args = parser.parse_args()
    build(args.inputs, args.out, args.sample_only)
