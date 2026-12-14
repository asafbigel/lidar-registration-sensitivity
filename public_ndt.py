"""NDT only on the historical three-second smoke protocol, separate from primary."""

import argparse, sys, re, zipfile
from pathlib import Path
from dataclasses import asdict
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent / "study/src"))
from lidar_study.config import Config, LocalConfig
from lidar_study.data import prepare
from lidar_study.experiment import reference_flags
from lidar_study.geometry import (
    perturbations,
    transform_points,
    fit_metrics,
    pose_errors,
)
from lidar_study.registration import LocalRegistration
from lidar_study.storage import read_json, write_json, file_hash


def import_zip(path, aerial, root):
    import open3d as o3d
    from plyfile import PlyData, PlyElement

    aerial = aerial.resolve(strict=True)
    if (
        file_hash(path)
        != "68cee6f8d63a750be87edd798427a90268ff198b893fbf1b46361a7e21021b96"
    ):
        raise ValueError("Expected the original Fraunhofer mls1tumcc3sec.zip")
    scans = root / "LIDAR_SCANS"
    for name in ["laserscanner1", "laserscanner2", "fused_scans"]:
        (scans / name).mkdir(parents=True)
    with zipfile.ZipFile(path) as z:
        ids = sorted(
            Path(k).stem
            for k in z.namelist()
            if re.fullmatch(r"laserscanner1/[0-9]+\.pcd", k)
        )
        if len(ids) != 30:
            raise ValueError("Expected 30 scan IDs")
        for i in ids:
            clouds = []
            for sensor in (1, 2):
                name = f"laserscanner{sensor}/{i}.pcd"
                p = scans / name
                p.write_bytes(z.read(name))
                xyz = np.asarray(o3d.io.read_point_cloud(str(p)).points)
                clouds.append(xyz[np.isfinite(xyz).all(axis=1)].copy())
            xyz = np.concatenate(clouds).astype("<f4")
            vertices = (
                np.ascontiguousarray(xyz).view([(k, "<f4") for k in "xyz"]).reshape(-1)
            )
            PlyData([PlyElement.describe(vertices, "vertex")], byte_order="<").write(
                str(scans / "fused_scans" / (i + ".ply"))
            )
    (root / "ALIGNED_AERIAL").mkdir()
    (root / "ALIGNED_AERIAL/AERIAL_ALIGNED.ply").symlink_to(aerial)


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prepared", type=Path)
    src.add_argument("--zip", type=Path)
    p.add_argument("--aerial", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    if a.zip and not a.aerial:
        p.error("Supply the aligned aerial PLY")
    out = a.out.resolve()
    if a.prepared and out.is_relative_to(a.prepared.resolve()):
        p.error("Keep outputs separate")
    out.mkdir(parents=True)
    cfg = Config(
        dataset=str(out / "data"),
        output=str(out / "prepared"),
        locations=1,
        submap_length_m=5.0,
        translation_m=[0.0, 2.0],
        yaw_deg=[0.0, 5.0],
        directions=1,
        arms=["ndt"],
        local=LocalConfig(threads=1),
    )
    base = a.prepared or out / "prepared"
    if a.zip:
        import_zip(a.zip, a.aerial, out / "data")
        base.mkdir()
        prepare(cfg)
    manifest = read_json(base / "pairs.json")
    if len(manifest["pairs"]) != 1:
        raise ValueError("Expected one public sample location")
    pair = manifest["pairs"][0]
    path = base / pair["file"]
    if pair["middle_scan_id"] != "04075" or file_hash(path) != pair["sha256"]:
        raise ValueError("Wrong public pair")
    seed = int(
        np.random.SeedSequence([cfg.seed, int(pair["middle_scan_id"])]).generate_state(
            1
        )[0]
    )
    starts = perturbations(cfg.translation_m, cfg.yaw_deg, 1, seed)
    old = base / "records" / pair["location"]
    for r in starts:
        if old.exists():
            for method in ("icp", "plane_icp", "gicp"):
                saved = read_json(old / f"{method}__{r.id}.json")
                if saved["pair_sha256"] != pair["sha256"] or not np.array_equal(
                    saved["initial_transform"], r.matrix
                ):
                    raise ValueError("Historical start mismatch")
    if a.prepare_only:
        return
    with np.load(path) as f:
        s, t = f["source"], f["target"]
    solver = LocalRegistration(s, t, cfg.local, cfg.voxel_size_m)
    tree = cKDTree(t)
    fit = lambda b: fit_metrics(transform_points(s, b.transform), tree)
    ref = solver.align("ndt", np.eye(4))
    flags = reference_flags(ref, fit(ref), cfg)
    rows = []
    for r in starts:
        zero = np.array_equal(r.matrix, np.eye(4))
        b = ref if zero else solver.align("ndt", r.matrix)
        rows.append(
            dict(
                id=r.id,
                init=r.matrix,
                reused_zero=zero,
                result=asdict(b),
                fit=fit(b),
                error=pose_errors(np.linalg.solve(ref.transform, b.transform)),
            )
        )
    write_json(
        out / "public_ndt.json",
        dict(
            scan=pair["middle_scan_id"],
            pair_sha256=pair["sha256"],
            reference=asdict(ref),
            ref_fit=fit(ref),
            flags=flags,
            rows=rows,
        ),
    )
    print("public smoke", len(rows), "including zero, flags", flags)


if __name__ == "__main__":
    main()
