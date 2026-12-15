"""Check public preparation against original file hashes and optional local archives."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from build_tum import DZ, MAP, SCANS
from fetch_tum import sha
from portable_reconstruction.frames import apply, displacement_at
from portable_reconstruction.io import decode_ply, xyz

# SHA-256 over complete original files concatenated in ascending public ID order.
SERIES = {
    "laserscanner1": "803c883b55550a24b5e3399dacc9c5290ad332d63821acebf114c99e092a062b",
    "laserscanner2": "401d92f6b1fa98c71fb2946fc41ed1bb03b5abf4300fbdb1d0f91a638c4e67d6",
    "fused_scans": "2ca498f2b05bb6177edf9f1e5eb5a41fee40ed581fcbee0559a900d96c33a661",
}
MAPS = {
    "AERIAL_LOCAL.ply": "a1d00a8ec7485dc431da7d2db13a52d034dbb2e4f6d2120be1a8825319fa7a12",
    MAP: "ec3b53668572570a3f5ab6a767be97457491bf41fb08c80e0e68f9398fff0d6a",
}


def read(path):
    return json.loads(path.read_text())


def check_build(data):
    manifest = read(data / "manifest.json")
    for folder, expected in SERIES.items():
        digest = hashlib.sha256()
        ext = "ply" if folder == "fused_scans" else "pcd"
        for s in SCANS:
            digest.update((data / "LIDAR_SCANS" / folder / f"{s}.{ext}").read_bytes())
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected content in {folder}")
    if "aerial" in manifest:
        for name, expected in MAPS.items():
            if sha(data / name) != expected:
                raise ValueError(f"Map differs from original: {name}")
    return dict(pcd=60, fused=30, maps=2 if "aerial" in manifest else 0)


def check_calibration(root):
    meta = read(root / "dsm_targets/calibrated_z_from_train10/calibration_manifest.json")
    rows = read(root / "gicp_diagnostics/fullroute20/laserscanner1_d3/results.json")
    dz = {}
    for row in rows:
        if row["frame"] in meta["training_frame_ids"]:
            point = np.array([row[f"viewpoint_{a}"] for a in "xyz"])
            d = displacement_at(np.array(row["matrix"]), point)
            np.testing.assert_allclose(d, [row[k] for k in ("dx", "dy", "dz")], atol=1e-6, rtol=0)
            dz[row["frame"]] = d[2]
    if len(dz) != 10 or set(dz) != set(meta["training_frame_ids"]):
        raise ValueError("Incomplete historical calibration")
    shift = -float(np.median(list(dz.values())))
    np.testing.assert_allclose([shift, meta["z_shift_m"]], DZ, atol=1e-9, rtol=0)
    return shift


def check_view(run, config):
    view = run / "view"
    pose = read(view / "poses.json")
    nominal, moved, target = [
        xyz(decode_ply((view / f"{s}.ply").read_bytes())[0]) for s in ("nominal", "shifted", "map")
    ]
    scan = config["scan"]
    label = read(run / "labels/primary" / f"{scan}.json")
    if config["case"]:
        np.testing.assert_array_equal(pose["init"], label["starts"][config["case"]])
    origin, G = np.array(label["origin"]), np.array(label["G"])
    with np.load(run / "inputs/primary" / f"{scan}.npz") as arrays:
        np.testing.assert_array_equal(nominal, (apply(arrays["source"], G) + origin).astype("f4"))
        np.testing.assert_array_equal(target, (arrays["target"] + origin).astype("f4"))
    dx, dy, yaw = config["dx_dy_m_yaw_deg"]
    angle = np.deg2rad(yaw)
    c, s = np.cos(angle), np.sin(angle)
    pivot = G[:3, 3] + origin
    expected = (
        (nominal - pivot) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + pivot + [dx, dy, 0]
    )
    np.testing.assert_allclose(moved, expected, rtol=0, atol=5e-5)
    np.testing.assert_allclose(
        apply(moved, np.array(pose["undo_in_enu"])), nominal, rtol=0, atol=5e-5
    )


def check_pairs(run, archive):
    config = read(run / "run.json")
    full = config["mode"] == "frozen"
    if archive and not full:
        raise ValueError("Public demo cannot be scored against study sites")
    check_view(run, config)
    expected = {"primary": 32, "voxel1": 8, "cap10k": 8, "prior10": 8} if full else {"primary": 30}
    total = exact = starts = comparisons = 0
    for stage, count in expected.items():
        files = sorted((run / "inputs" / stage).glob("*.npz"))
        if len(files) != count or (not full and tuple(p.stem for p in files) != SCANS):
            raise ValueError(f"Wrong set of pairs in {stage}")
        for path in files:
            scan = path.stem
            label_path = Path("labels") / stage / f"{scan}.json"
            meta = read(run / label_path)
            if sha(path) != meta["sha256"]:
                raise ValueError(f"Modified input {path}")
            poses = meta["starts"]
            np.testing.assert_allclose(poses["t0_y0_d0"], meta["G"], atol=1e-12, rtol=0)
            with np.load(path) as pair:
                if set(pair.files) != {"source", "target"}:
                    raise ValueError("Unexpected input field")
                for array in pair.values():
                    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
                        raise ValueError(f"Invalid array in {path}")
                if archive:
                    original = archive / path.relative_to(run)
                    saved = read(archive / label_path)
                    if sha(original) != saved["sha256"]:
                        raise ValueError("Historical digest mismatch")
                    exact += int(sha(original) == meta["sha256"])
                    with np.load(original) as ref:
                        for key in pair.files:
                            np.testing.assert_allclose(pair[key], ref[key], atol=1e-10, rtol=0)
                    for key in ("G", "prior", "origin", "raw_count"):
                        np.testing.assert_allclose(meta[key], saved[key], atol=1e-12, rtol=0)
                    stages = [stage]
                    if stage == "primary" and (run / "inputs/voxel1" / path.name).exists():
                        stages += ["gate1.5", "gate6"]
                    for variant in stages:
                        old = read(archive / "local" / variant / f"{scan}.json")
                        if old["input_sha256"] != saved["sha256"] or len(old["methods"]) != 4:
                            raise ValueError("Incorrect local run")
                        for method in old["methods"].values():
                            rows = method["rows"]
                            if len(rows) != len(poses) or {r["id"] for r in rows} != set(poses):
                                raise ValueError("Inconsistent perturbation grid")
                            np.testing.assert_allclose(
                                [poses[r["id"]] for r in rows],
                                [r["init"] for r in rows],
                                atol=1e-12,
                                rtol=0,
                            )
                            comparisons += len(rows)
            total += 1
            starts += len(poses)
    return dict(
        pairs=total,
        initial_poses=starts,
        review_scan=config["scan"],
        byte_identical_npz=exact if archive else None,
        archive_pose_checks=comparisons,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--calibration-root", type=Path)
    args = parser.parse_args()
    if args.archive and not args.pairs:
        parser.error("--archive needs --pairs")
    result = check_build(args.data)
    if args.calibration_root:
        result["recomputed_shift_m"] = check_calibration(args.calibration_root)
    if args.pairs:
        result.update(check_pairs(args.pairs, args.archive))
    print(json.dumps(result, indent=2))
