"""Execute the approved single-timestamp study using the existing research engine."""

from __future__ import annotations

import argparse
import copy
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .approved_data import select_spatial_indices
from .config import Config
from .data import prepare, read_pcd_header
from .experiment import run
from .geometry import perturbations, pose_errors, rigid_transform, transform_points
from .registration import ALL_LOCAL_TYPES as LOCAL_TYPES, LocalRegistration, fpfh_registration, learned_registration
from .storage import digest, environment, file_hash, read_json, write_json

ORIGINAL = Path(os.environ.get("LIDAR_RUNTIME", Path(__file__).resolve().parents[2]))
PROJECT = Path(__file__).resolve().parents[2]
PROPOSAL = Path(os.environ.get("LIDAR_PROPOSAL", "proposal.pdf"))


def configuration(output, selection, count):
    config = Config()
    config.output = str(output)
    config.source_unit = "paired_scan"
    config.submap_length_m = 0.0
    config.shared_point_limit = 20000
    config.selection_manifest = str(selection)
    config.locations = count
    config.translation_m = [0, 2, 5, 10, 20]
    config.yaw_deg = [0, 2, 5, 10, 20]
    config.arms = ["icp", "plane_icp", "gicp", "vgicp", "fpfh", "geotransformer"]
    config.local.threads = 1
    config.learned.repository = str(ORIGINAL / "third_party/GeoTransformer")
    config.learned.checkpoint = str(ORIGINAL / "weights/geotransformer-kitti.pth.tar")
    config.learned.python = str(ORIGINAL / ".venv/bin/python")
    config.learned.point_limit = 20000
    config.learned.attention_chunk_size = 64
    config.learned.deterministic = True
    config.validate()
    return config


def freeze_locations(output, config, explicit=None):
    path = output / "locations.json"
    if path.exists():
        return read_json(path)
    trajectory_path = ORIGINAL / "outputs/course_pilot_20261031/primary/trajectory.csv"
    trajectory = pd.read_csv(trajectory_path, dtype={"scan_id": str})
    development = []
    known_scan_ids = set()
    for manifest in sorted((ORIGINAL / "outputs").rglob("pairs.json")):
        for pair in read_json(manifest)["pairs"]:
            known_scan_ids.update(pair.get("scan_ids", []))
            known_scan_ids.add(pair["middle_scan_id"])
            development.append(
                {
                    "manifest": str(manifest),
                    "center": pair["crop_center"],
                    "radius_m": pair["crop_radius_m"],
                }
            )
    for manifest in sorted((ORIGINAL / "outputs").rglob("preparation.json")):
        doc = read_json(manifest)
        for pair in doc.get("pairs", []):
            known_scan_ids.add(pair["scan_id"])
            development.append(
                {
                    "manifest": str(manifest),
                    "center": pair["origin"],
                    "radius_m": doc["target_crop_radius_xy_m"],
                }
            )
    xy = trajectory[["x", "y"]].to_numpy()
    if explicit:
        selected = [int(np.flatnonzero(trajectory.scan_id == value)[0]) for value in explicit]
    else:
        # Excludes recorded source IDs, but deliberately makes no held-out claim.
        allowed = ~trajectory.scan_id.isin(known_scan_ids).to_numpy()
        selected = select_spatial_indices(xy, config.locations, allowed)
    locations = []
    for index in selected:
        scan_id = str(trajectory.iloc[index].scan_id)
        paths = [
            Path(config.dataset) / "LIDAR_SCANS" / sensor / f"{scan_id}.pcd"
            for sensor in ("laserscanner1", "laserscanner2")
        ]
        origin = np.mean(
            [np.array(read_pcd_header(p)["VIEWPOINT"][:3], dtype=float) for p in paths], axis=0
        )
        np.testing.assert_allclose(
            origin, trajectory.iloc[index][["x", "y", "z"]].to_numpy(dtype=float), rtol=0, atol=1e-8
        )
        locations.append(
            {
                "scan_id": scan_id,
                "origin": origin,
                "source_sha256": {str(p): file_hash(p) for p in paths},
                "spatial_group_80m_grid": np.floor(origin[:2] / 80).astype(int).tolist(),
            }
        )
    selected_xy = np.array([loc["origin"][:2] for loc in locations])
    distances = np.linalg.norm(selected_xy[:, None] - selected_xy[None, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    result = {
        "state": "frozen",
        "locations": locations,
        "selection_policy": (
            "Explicit development smoke IDs"
            if explicit
            else "Centroid-first XY farthest-point; excludes recorded source IDs; "
            "no registration outcomes used."
        ),
        "min_selected_center_distance_m": float(distances.min()) if len(locations) > 1 else None,
        "scope": "Spatially distributed within-region evaluation; not geographically held-out.",
        "known_development_crops": development,
        "development_inventory_complete": False,
        "development_limit": (
            "Older GUI runs and manual exposure may cover additional areas; "
            "exact-ID exclusion does not remove shared geometry."
        ),
        "trajectory_path": str(trajectory_path),
        "trajectory_sha256": file_hash(trajectory_path),
        "proposal_sha256": file_hash(PROPOSAL),
    }
    write_json(path, result)
    return result


def attempt_registration(method, source, target, local, initial, config, seed, pair_path, workdir):
    """Return failures explicitly, including technical errors; never invent a pose."""
    coarse = None
    try:
        if method in LOCAL_TYPES:
            result = local.align(method, initial)
        else:
            coarse = (
                fpfh_registration(source, target, config, seed)
                if method == "fpfh"
                else learned_registration(pair_path, config, seed, workdir)
            )
            result = local.align("plane_icp", coarse.transform)
        return {
            "status": "ok",
            "result": asdict(result),
            "coarse_result": asdict(coarse) if coarse else None,
        }
    except Exception as error:
        return {
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
            "failure_category": getattr(error, "category", "technical_error"),
            "result": None,
            "coarse_result": asdict(coarse) if coarse else None,
        }


def controls(config, primary, output):
    output.mkdir(parents=True, exist_ok=True)
    pair = read_json(primary / "pairs.json")["pairs"][0]
    with np.load(primary / pair["file"]) as data:
        source = data["source"]
    rng = np.random.default_rng(config.seed)
    source = source[np.sort(rng.choice(len(source), min(6000, len(source)), replace=False))]
    truth = rigid_transform([3, -2, 1], 12)
    target = transform_points(source, truth)
    initial = rigid_transform([2, 0, 0], 5) @ truth
    pair_path = output / "pair.npz"
    if not pair_path.exists():
        np.savez_compressed(pair_path, source=source, target=target)
    local = LocalRegistration(source, target, config.local, config.voxel_size_m)
    rows = []
    for method in config.arms:
        path = output / f"{method}.json"
        if path.exists():
            row = read_json(path)
        else:
            row = attempt_registration(
                method,
                source,
                target,
                local,
                initial,
                config,
                config.seed,
                pair_path,
                output / "model",
            )
            row.update(method=method, truth=truth, passed=False)
            if row["status"] == "ok":
                errors = pose_errors(np.linalg.inv(truth) @ row["result"]["transform"])
                row.update(
                    errors=errors,
                    passed=bool(
                        errors["translation_error_m"] < 0.1 and errors["rotation_error_deg"] < 0.5
                    ),
                )
            write_json(path, row)
        rows.append(row)
        print(f"control {method}: {row['status']} passed={row['passed']}", flush=True)
    return rows


def validate_saved(config, stage, prepared):
    pairs = read_json(prepared / "pairs.json")["pairs"]
    checked, expected = 0, 0
    for pair in pairs:
        if file_hash(prepared / pair["file"]) != pair["sha256"]:
            raise ValueError("Prepared pair changed")
        seed = int(
            np.random.SeedSequence([config.seed, int(pair["middle_scan_id"])]).generate_state(1)[0]
        )
        trials = perturbations(config.translation_m, config.yaw_deg, config.directions, seed)
        expected_ids = set()
        for method in config.arms:
            ids = (
                ["reference"] + [t.id for t in trials] if method in LOCAL_TYPES else ["fixed_pair"]
            )
            expected_ids.update(f"{method}__{trial_id}.json" for trial_id in ids)
        paths = list((stage / "records" / pair["location"]).glob("*.json"))
        if {p.name for p in paths} != expected_ids:
            raise ValueError("Missing or unexpected trial records")
        expected += len(expected_ids)
        for path in paths:
            row = read_json(path)
            if row["kind"] != "reference" and row["pair_sha256"] != pair["sha256"]:
                raise ValueError("Pair mismatch")
            if row["status"] == "ok" and row.get("reference_transform") is not None:
                residual = np.linalg.inv(row["reference_transform"]) @ row["transform"]
                np.testing.assert_allclose(residual, row["residual"], atol=1e-10, rtol=0)
                errors = pose_errors(residual)
                for key in ("translation_error_m", "yaw_error_deg", "rotation_error_deg"):
                    np.testing.assert_allclose(row[key], errors[key], atol=1e-8, rtol=0)
                assert bool(row["success_1m_5deg"]) == bool(
                    errors["translation_error_m"] < 1 and abs(errors["yaw_error_deg"]) < 5
                )
            if row["status"] == "failed" and "transform" in row:
                raise ValueError("Failed row must not contain a fabricated pose")
            checked += 1
    return {"passed": checked == expected, "checked_records": checked, "expected_records": expected}


def repeats(config, primary, output):
    output.mkdir(parents=True, exist_ok=True)
    pair = read_json(primary / "pairs.json")["pairs"][0]
    with np.load(primary / pair["file"]) as data:
        source, target = data["source"], data["target"]
    local = LocalRegistration(source, target, config.local, config.voxel_size_m)
    seed = int(
        np.random.SeedSequence([config.seed, int(pair["middle_scan_id"])]).generate_state(1)[0]
    )
    trial = perturbations(config.translation_m, config.yaw_deg, config.directions, seed)[-1]
    rows = []
    for method in config.arms:
        path = output / f"{method}.json"
        if path.exists():
            rows.append(read_json(path))
            continue
        saved = read_json(
            primary
            / "records"
            / pair["location"]
            / f"{method}__{trial.id if method in LOCAL_TYPES else 'fixed_pair'}.json"
        )
        row = attempt_registration(
            method,
            source,
            target,
            local,
            trial.matrix,
            config,
            seed,
            primary / pair["file"],
            output / "repeat_model",
        )
        row.update(method=method, exact=False, failure_outcome_repeated=False)
        if saved["status"] == row["status"] == "ok":
            expected_pose = (
                saved["transform"] if method in LOCAL_TYPES else saved["coarse_result"]["transform"]
            )
            actual_pose = (
                row["result"]["transform"]
                if method in LOCAL_TYPES
                else row["coarse_result"]["transform"]
            )
            row["exact"] = bool(np.array_equal(expected_pose, actual_pose))
            row["max_abs_difference"] = float(
                np.max(np.abs(np.asarray(expected_pose) - actual_pose))
            )
        elif saved["status"] == row["status"] == "failed":
            row["failure_outcome_repeated"] = saved.get("failure_category") == row.get(
                "failure_category"
            )
        write_json(path, row)
        rows.append(row)
    result = {
        "scope": (
            "One separately repeated case per method at first location; "
            "not an additional study sample."
        ),
        "all_exact": all(r["exact"] for r in rows),
        "all_outcomes_agree": all(r["exact"] or r["failure_outcome_repeated"] for r in rows),
        "rows": rows,
    }
    write_json(output / "verification.json", result)
    return result


def execute(output, count, resume=False, smoke=False):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise ValueError("Use the single-thread launcher")
    if output.exists() and not resume:
        raise ValueError("Output exists; choose a new output or explicit --resume")
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "study.json"
    config = configuration(output / "primary", output / "locations.json", count)
    if smoke:
        config.translation_m = [0, 2]
        config.yaw_deg = [0, 5]
        config.directions = 1
    locations = freeze_locations(output, config, ["06413", "02091"] if smoke else None)
    numeric_hashes = {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")}
    signature = digest(
        {
            "config": config.as_dict(),
            "locations": locations,
            "source": numeric_hashes,
            "checkpoint": file_hash(Path(config.learned.checkpoint)),
            "smoke": smoke,
        }
    )
    if state_path.exists():
        state = read_json(state_path)
        if state["signature"] != signature:
            raise ValueError("Code/config/inputs changed; cannot resume")
    else:
        state = {
            "state": "running",
            "signature": signature,
            "started_unix": time.time(),
            "active_invocation_s": 0.0,
            "protocol": "approved_paired_single_timestamp",
            "smoke": smoke,
            "config": config.as_dict(),
            "source_sha256": numeric_hashes,
            "environment": environment(),
            "proposal_path": str(PROPOSAL),
            "proposal_sha256": file_hash(PROPOSAL),
            "approval": "User confirmed instructor approval; user instructed execution.",
            "held_out": False,
            "training_performed": False,
            "stages": {},
            "sensitivity_plan": {
                "gate_m": [1.5, 3, 6],
                "voxel_m": [0.5, 1.0],
                "shared_point_cap": [20000, 10000],
                "crop_prior_error_m": [0, 10],
            },
            "history_pooled": False,
            "authorship": (
                "Existing evaluation/integration code continued with AI assistance; "
                "external algorithms and weights retained."
            ),
        }
        write_json(state_path, state)
    begun = time.perf_counter()
    try:
        prepare(config)
        positive = controls(config, output / "primary", output / "control")
        if not all(row["passed"] for row in positive):
            state["state"] = "control_failed"
            return state
        stages = [("primary", config, output / "primary", None)]
        for gate in (1.5, 6.0):
            cfg = copy.deepcopy(config)
            cfg.output = str(output / f"gate_{gate:g}m")
            cfg.local.max_correspondence_distance_m = gate
            stages.append((f"gate_{gate:g}m", cfg, output / "primary", output / "primary"))
        for name, changes in [
            ("voxel_1m", {"voxel_size_m": 1.0}),
            ("cap_10000", {"shared_point_limit": 10000}),
            ("prior_10m", {"prior_error_m": 10.0}),
        ]:
            cfg = copy.deepcopy(config)
            cfg.output = str(output / name)
            for key, value in changes.items():
                setattr(cfg, key, value)
            cfg.learned.point_limit = cfg.shared_point_limit
            stages.append((name, cfg, Path(cfg.output), None))
        for name, cfg, prepared, coarse in stages:
            if state["stages"].get(name, {}).get("complete"):
                validate_saved(cfg, Path(cfg.output), prepared)
                if state["stages"][name].get("technical_errors"):
                    state["state"] = "technical_errors"
                    return state
                continue
            state["current_stage"] = name
            write_json(state_path, state)
            if prepared == Path(cfg.output):
                prepare(cfg)
            print(f"STAGE {name} started", flush=True)
            rows = run(cfg, prepared_root=prepared, coarse_root=coarse)
            audit = validate_saved(cfg, Path(cfg.output), prepared)
            technical = sum(row.get("failure_category") == "technical_error" for row in rows)
            state["stages"][name] = {
                "complete": True,
                "records": len(rows),
                "audit": audit,
                "technical_errors": technical,
                "no_solution": sum(row.get("failure_category") == "no_solution" for row in rows),
            }
            write_json(state_path, state)
            print(
                f"STAGE {name} complete: {len(rows)} records; technical errors={technical}",
                flush=True,
            )
            if technical:
                state["state"] = "technical_errors"
                return state
        verification = repeats(config, output / "primary", output / "verification")
        state["state"] = "complete" if verification["all_outcomes_agree"] else "verification_failed"
        state["controls_passed"] = True
        state["verification"] = {k: v for k, v in verification.items() if k != "rows"}
    except BaseException as error:
        state["state"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "error"
        state["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        state["active_invocation_s"] += time.perf_counter() - begun
        state["elapsed_calendar_s"] = time.time() - state["started_unix"]
        write_json(state_path, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    result = execute(args.output.resolve(), 2 if args.smoke else 20, args.resume, args.smoke)
    print(result["state"], flush=True)
    return 0 if result["state"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
