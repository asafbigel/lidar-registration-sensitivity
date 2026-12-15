"""Prepare local pairs, initial poses and CloudCompare layers. No registration."""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from build_tum import COLORS, DZ, MAP, SCANS, decode, write_ply
from fetch_tum import sha
from portable_reconstruction.frames import apply, viewpoint
from portable_reconstruction.io import decode_ply, pcd_header, xyz
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lidar_study.geometry import (  # noqa: E402
    perturbations,
    rigid_transform,
    voxel_downsample,
    world_transform,
)

SEED = 20261101
GRID = [0, 2, 5, 10, 20]
LEVEL = np.array(
    [
        [0.894353552196029, -0.007723960802096557, 0.44729415836099684],
        [-0.007723960802096557, 0.9994352903319285, 0.03270230677890571],
        [-0.44729415836099684, -0.03270230677890571, 0.8937888425279574],
    ]
)


def pcd_paths(root, scan):
    if not re.fullmatch(r"[0-9]{5}", scan):
        raise ValueError("Expected a five-digit scan ID")
    return [root / f"laserscanner{i}/{scan}.pcd" for i in (1, 2)]


def pose(path):
    with path.open("rb") as f:
        return viewpoint(pcd_header(f)[0])


def prior_at(root, scan):
    xy = np.mean([pose(p)[:2, 3] for p in pcd_paths(root, scan)], axis=0)
    return np.round(xy / 10) * 10


def full_sites(root, path):
    frozen = json.loads(path.read_text())
    up = np.median(
        [pose(pcd_paths(root, s)[0])[2, :3] for s in frozen["up_calibration_ids"]], axis=0
    )
    level = Rotation.align_vectors([[0.0, 0.0, 1.0]], [up / np.linalg.norm(up)])[0].as_matrix()
    np.testing.assert_allclose(level, frozen["sensor_to_level"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(level, LEVEL, atol=1e-12, rtol=0)
    ids = sorted(
        p.stem for p in (root / "laserscanner1").glob("*.pcd") if re.fullmatch(r"[0-9]{5}", p.stem)
    )
    sites = frozen["sites"]
    if len(ids) != 8878 or len(sites) != 32 or len({s["scan"] for s in sites}) != 32:
        raise ValueError("Expected the full trajectory and 32 distinct frozen sites")
    for site in sites:
        k = ids.index(site["scan"])
        if k < 50 or ids[k - 50] != site["prior_frame"]:
            raise ValueError("Inconsistent prior frame")
        np.testing.assert_array_equal(prior_at(root, ids[k - 50]), site["prior"])
    return sites


def downsample(points, scan, stream, stage):
    v = voxel_downsample(points, 1.0 if stage == "voxel1" else 0.5)
    if len(v) < 200:
        raise ValueError("Too few points")
    limit = 10000 if stage == "cap10k" else 20000
    if len(v) <= limit:
        return v
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(scan), stream]))
    return v[np.sort(rng.choice(len(v), limit, replace=False))]


def make_source(sensors):
    w = sensors[0][1]
    parts = []
    for points, sensor in sensors:
        keep = np.linalg.norm(points - sensor[:3, 3], axis=1) <= 60
        parts.append(((points[keep] - w[:3, 3]) @ w[:3, :3]) @ LEVEL.T)
    return np.concatenate(parts)


def grid(scan):
    return perturbations(GRID, GRID, 3, SEED + int(scan))


def starts(scan, G):
    pivot = G[:3, 3]
    return {d.id: (world_transform(d.matrix, pivot) @ G).tolist() for d in grid(scan)}


def save_pair(out, stage, site, sensors, aerial, tree):
    scan = site["scan"]
    prior = np.array(site["prior"], float)
    if stage == "prior10":
        a = np.random.default_rng(int(scan) + 102).uniform(-np.pi, np.pi)
        prior += 10 * np.array([np.cos(a), np.sin(a)])
    idx = np.sort(tree.query_ball_point(prior, 80.0))
    if len(idx) < 200:
        raise ValueError(f"{scan}: empty or insufficient map crop")
    crop = aerial[idx]
    origin = np.r_[prior, np.median(crop[:, 2])]
    G = sensors[0][1].copy()
    G[:3, :3] = G[:3, :3] @ LEVEL.T
    G[:3, 3] -= origin
    source = downsample(make_source(sensors), scan, 100, stage)
    target = downsample(crop - origin, scan, 101, stage)
    pair = out / "inputs" / stage / f"{scan}.npz"
    label = out / "labels" / stage / f"{scan}.json"
    for p in (pair, label):
        p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pair, source=source, target=target)
    meta = dict(
        G=G.tolist(),
        origin=origin.tolist(),
        prior=prior.tolist(),
        prior_frame=site["prior_frame"],
        raw_count=len(idx),
        sha256=sha(pair),
        raw_sha256=site["raw_sha256"],
        starts=starts(scan, G),
    )
    label.write_text(json.dumps(meta, indent=2) + "\n")
    return G, origin, source, target, idx


def review(out, sensors, pair, aerial, before, delta):
    G, origin, source, target, idx = pair
    # All inspection files use the same MLS ENU coordinates.
    view = out / "view"
    init = world_transform(delta, G[:3, 3]) @ G
    reference = apply(source, G) + origin
    moved = apply(source, init) + origin
    np.testing.assert_allclose(
        apply(moved - origin, np.linalg.inv(init)), source, atol=1e-10, rtol=0
    )
    for i, (points, w) in enumerate(sensors):
        keep = np.linalg.norm(points - w[:3, 3], axis=1) <= 60
        write_ply(view / f"sensor_{i + 1}.ply", [points[keep]], [COLORS[i]])
    for name, points, rgb in [
        ("map", target + origin, (174, 186, 199)),
        ("nominal", reference, (30, 220, 175)),
        ("shifted", moved, (255, 122, 38)),
        ("als_before", before[idx], (254, 166, 55)),
        ("als_aligned", aerial[idx], (38, 193, 255)),
    ]:
        write_ply(view / f"{name}.ply", [points], [rgb])
    (view / "poses.json").write_text(
        json.dumps(
            dict(
                local_origin_enu=origin.tolist(),
                G=G.tolist(),
                delta=delta.tolist(),
                init=init.tolist(),
                undo_in_enu=world_transform(np.linalg.inv(delta), G[:3, 3] + origin).tolist(),
            ),
            indent=2,
        )
        + "\n"
    )


def prepare(data, out, full_mls, sites_file, scan, offset, case=None):
    if not np.isfinite(offset).all() or bool(full_mls) != bool(sites_file):
        raise ValueError("Use finite offsets. Supply --full-mls and --sites together.")
    manifest = json.loads((data / "manifest.json").read_text())
    for name, key in [(MAP, "aligned_sha256"), ("AERIAL_LOCAL.ply", "raw_local_sha256")]:
        if sha(data / name) != manifest["aerial"][key]:
            raise ValueError(f"Map changed: {name}")
    root = full_mls or data / "LIDAR_SCANS"
    if full_mls:
        sites = full_sites(root, sites_file)
    else:
        sites = [
            dict(
                scan=s,
                prior=prior_at(root, SCANS[0]),
                prior_frame=SCANS[0],
                raw_sha256=[r["sha256"] for r in manifest["scans"][s]["sensors"]],
            )
            for s in SCANS
        ]
    scan = scan or (sites[0]["scan"] if full_mls else "04078")
    if scan not in {s["scan"] for s in sites}:
        raise ValueError("Review scan outside selected set")
    if case:
        choices = {d.id: d.matrix for d in grid(scan)}
        if case not in choices:
            raise ValueError("Unknown or deduplicated initial pose. Check labels/primary.")
        delta = choices[case]
        offset = [*delta[:2, 3], np.degrees(np.arctan2(delta[1, 0], delta[0, 0]))]
    else:
        delta = rigid_transform([offset[0], offset[1], 0], offset[2])
    out.mkdir(parents=True, exist_ok=False)
    aerial = xyz(decode_ply((data / MAP).read_bytes())[0])
    tree = cKDTree(aerial[:, :2])
    counts = {}
    for site in sites:
        s = site["scan"]
        paths = pcd_paths(root, s)
        if [sha(p) for p in paths] != site["raw_sha256"]:
            raise ValueError(f"Unexpected scan digest at {s}")
        sensors = [decode(p.read_bytes()) for p in paths]
        stages = ["primary"]
        if full_mls and site["rank"] % 4 == 1:
            stages.extend(["voxel1", "cap10k", "prior10"])
        for stage in stages:
            pair = save_pair(out, stage, site, sensors, aerial, tree)
            counts[stage] = counts.get(stage, 0) + 1
            if s == scan and stage == "primary":
                before = xyz(decode_ply((data / "AERIAL_LOCAL.ply").read_bytes())[0])
                review(out, sensors, pair, aerial, before, delta)
                del before
        print(s, *stages, flush=True)
    run = dict(
        mode="frozen" if full_mls else "public_demo",
        pairs=counts,
        scan=scan,
        case=case,
        dx_dy_m_yaw_deg=offset,
        map_z_m=DZ,
        map_sha256=sha(data / MAP),
        sites_sha256=sha(sites_file) if sites_file else None,
    )
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scan", help="Five-digit ID to display in CloudCompare")
    parser.add_argument(
        "--full-mls", type=Path, help="Authorized directory containing laserscanner1 and 2"
    )
    parser.add_argument("--sites", type=Path, help="Frozen study sites.json")
    parser.add_argument("--case", help="Use a grid ID such as t5_y10_d0 for the displayed shift")
    parser.add_argument("--dx", type=float)
    parser.add_argument("--dy", type=float)
    parser.add_argument("--yaw-deg", type=float)
    args = parser.parse_args()
    values = [args.dx, args.dy, args.yaw_deg]
    if args.case and any(v is not None for v in values):
        parser.error("Choose --case or explicit offsets")
    offset = [5.0, 0.0, 10.0] if all(v is None for v in values) else [v or 0.0 for v in values]
    prepare(args.data, args.out, args.full_mls, args.sites, args.scan, offset, args.case)
