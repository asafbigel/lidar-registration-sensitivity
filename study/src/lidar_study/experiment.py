from __future__ import annotations

import logging
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .config import Config
from .data import prepare
from .geometry import (
    fit_metrics,
    perturbations,
    pose_errors,
    residual,
    transform_points,
    world_transform,
)
from .registration import (
    ALL_LOCAL_TYPES as LOCAL_TYPES,
    LocalRegistration,
    RegistrationFailure,
    Result,
    fpfh_registration,
    learned_registration,
)
from .storage import digest, environment, file_hash, read_json, write_json

LOG = logging.getLogger(__name__)


def reference_flags(result: Result, fit: dict, config: Config) -> list[str]:
    errors = pose_errors(result.transform)
    checks = {
        "not_converged": not result.converged,
        "too_few_inliers": result.inliers < config.reference.min_inliers,
        "low_overlap": fit["overlap_1m"] < config.reference.min_overlap,
        "large_georeference_shift": errors["translation_error_m"]
        > config.reference.max_translation_m,
        "large_georeference_rotation": errors["rotation_error_deg"]
        > config.reference.max_rotation_deg,
        "ill_conditioned": result.hessian_condition is None
        or result.hessian_condition > config.reference.max_hessian_condition,
    }
    return [name for name, failed in checks.items() if failed]


def _record(
    pair: dict,
    method: str,
    kind: str,
    trial_id: str,
    result: Result,
    source: np.ndarray,
    tree: cKDTree,
    config: Config,
    reference: Result | None,
    flags: list[str],
    initial: np.ndarray,
    common_preprocessing_s: float,
    coarse: Result | None = None,
    magnitude: float | None = None,
    yaw: float | None = None,
    reference_fit: dict | None = None,
) -> dict:
    # small_gicp optimizes the original cloud starting at D, returning S = TD @ D.
    correction = result.transform @ np.linalg.inv(initial)
    error = residual(reference.transform, correction, initial) if reference is not None else None
    preprocessing_s = common_preprocessing_s + (coarse.preprocessing_s if coarse else 0)
    coarse_s = coarse.runtime_s if coarse else 0.0
    fit = fit_metrics(transform_points(source, result.transform), tree, config.overlap_thresholds_m)
    record = {
        "location": pair["location"],
        "method": method,
        "kind": kind,
        "trial_id": trial_id,
        "status": "ok",
        "reference_reliable": not flags,
        "reference_flags": flags,
        "pair_sha256": pair["sha256"],
        "georeference_overlap": pair["reference_fit"]["overlap_1m"],
        "reference_overlap": (reference_fit or fit)["overlap_1m"],
        "reference_transform": reference.transform if reference else None,
        "reference_method": method if kind in {"local", "reference"} else "plane_icp",
        "translation_m": magnitude,
        "yaw_deg": yaw,
        "initial_transform": initial,
        "correction_TD": correction,
        "transform": result.transform,
        "world_transform": world_transform(result.transform, pair["origin"]),
        "residual": error,
        "preprocessing_s": preprocessing_s,
        "coarse_s": coarse_s,
        "refinement_s": result.runtime_s,
        "total_s": preprocessing_s + coarse_s + result.runtime_s,
        "registration_s": preprocessing_s - pair["preprocessing_s"] + coarse_s + result.runtime_s,
        "converged": result.converged,
        "iterations": result.iterations,
        "result": asdict(result),
        "coarse_result": asdict(coarse) if coarse else None,
        "georeference_shift": pose_errors(result.transform),
        "fit": fit,
    }
    map_build = result.details.get("voxel_map_build_s", 0.0)
    if method == "vgicp" and not result.details.get("voxel_map_build_in_this_call", False):
        record["registration_s"] += map_build
    record["vgicp_map_build_s_charged"] = map_build
    if error is not None:
        record.update(pose_errors(error))
        record["initial_errors"] = pose_errors(np.linalg.inv(reference.transform) @ initial)
        record["map_axis_error_m"] = result.transform[:3, 3] - reference.transform[:3, 3]
        record["success_1m_5deg_so3"] = bool(
            record["translation_error_m"] < 1 and record["rotation_error_deg"] < 5
        )
        if coarse:
            record["coarse_reference_errors"] = pose_errors(
                np.linalg.inv(reference.transform) @ coarse.transform
            )
    return record


def run(
    config: Config,
    *,
    retry_failures: bool = False,
    prepared_root: Path | None = None,
    coarse_root: Path | None = None,
) -> list[dict]:
    if prepared_root is None:
        pairs = prepare(config)
        prepared_root = Path(config.output)
    else:
        cached = read_json(prepared_root / "pairs.json")
        for key in (
            "source_unit",
            "shared_point_limit",
            "selection_manifest",
            "dataset",
            "locations",
            "seed",
            "submap_length_m",
            "voxel_size_m",
            "crop_radius_m",
            "prior_error_m",
            "max_sensor_range_m",
            "scan_spacing_m",
            "max_route_jump_m",
        ):
            if cached["config"].get(key, Config().as_dict().get(key)) != config.as_dict()[key]:
                raise ValueError(f"Prepared pair configuration differs: {key}")
        pairs = cached["pairs"]
        for pair in pairs:
            if file_hash(prepared_root / pair["file"]) != pair["sha256"]:
                raise ValueError(f"Prepared pair changed: {pair['file']}")
    output = Path(config.output)
    manifest = read_json(prepared_root / "pairs.json")
    source_hashes = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    reused_coarse = {}
    if coarse_root is not None:
        for pair in pairs:
            for method in set(config.arms) - LOCAL_TYPES.keys():
                path = coarse_root / "records" / pair["location"] / f"{method}__fixed_pair.json"
                row = read_json(path)
                if row["pair_sha256"] != pair["sha256"]:
                    raise ValueError("Cannot reuse coarse estimates on a different pair")
                reused_coarse[(pair["location"], method)] = (path, row)
    signature = digest(
        {
            "pairs": manifest["signature"],
            "source": source_hashes,
            "config": config.as_dict(),
            "coarse_records": {str(path): file_hash(path) for path, _ in reused_coarse.values()},
        }
    )
    run_path = output / "run.json"
    if run_path.exists() and read_json(run_path)["signature"] != signature:
        raise ValueError("Implementation/configuration changed; run into a new output directory")
    if "geotransformer" in config.arms:
        for path in (config.learned.repository, config.learned.checkpoint, config.learned.python):
            if not Path(path).exists():
                raise FileNotFoundError(f"Missing {path}; run scripts/setup_learned.sh")
    if not run_path.exists():
        write_json(
            run_path,
            {
                "signature": signature,
                "source_sha256": source_hashes,
                "environment": environment(),
                "config": config.as_dict(),
                "prepared_root": str(prepared_root.resolve()),
                "timing_policy": (
                    "total_s is pipeline sum; shared pair preprocessing counted per attempt. "
                    "Global inference includes subprocess/model-load overhead. "
                    "Shared aerial load/index and actual sweep wall time are separate."
                ),
            },
        )
    start_run = time.perf_counter()
    records = []
    for pair in pairs:
        location = pair["location"]
        record_dir = output / "records" / location
        record_dir.mkdir(parents=True, exist_ok=True)
        with np.load(prepared_root / pair["file"], allow_pickle=False) as data:
            source, target = data["source"], data["target"]
        local = LocalRegistration(source, target, config.local, config.voxel_size_m)
        tree = cKDTree(target)
        common_preprocessing_s = pair["preprocessing_s"] + local.preprocessing_s
        methods = [method for method in config.arms if method in LOCAL_TYPES]
        reference_methods = list(methods)
        if any(method in config.arms for method in ("fpfh", "geotransformer")):
            if "plane_icp" not in reference_methods:
                reference_methods.append("plane_icp")
        references, reliability, reference_fits = {}, {}, {}
        for method in reference_methods:
            path = record_dir / f"{method}__reference.json"
            if path.exists() and not (retry_failures and read_json(path)["status"] == "failed"):
                row = read_json(path)
                result = Result(**row["result"]) if row["status"] == "ok" else None
                if result is not None:
                    result.transform = np.asarray(result.transform)
                flags = row["reference_flags"]
            else:
                try:
                    result = local.align(method, np.eye(4))
                    fit = fit_metrics(transform_points(source, result.transform), tree)
                    flags = reference_flags(result, fit, config)
                    row = _record(
                        pair,
                        method,
                        "reference",
                        "reference",
                        result,
                        source,
                        tree,
                        config,
                        None,
                        flags,
                        np.eye(4),
                        common_preprocessing_s,
                    )
                except Exception as error:
                    result, flags = None, ["reference_registration_failed"]
                    row = {
                        "location": location,
                        "method": method,
                        "kind": "reference",
                        "trial_id": "reference",
                        "status": "failed",
                        "error": str(error),
                        "failure_category": getattr(error, "category", "technical_error"),
                        "reference_reliable": False,
                        "reference_flags": flags,
                    }
                    LOG.error("%s %s reference: %s", location, method, error)
                write_json(path, row)
            references[method], reliability[method] = result, flags
            reference_fits[method] = row.get("fit")
            records.append(row)
            if flags:
                LOG.warning("%s %s T0 flagged: %s", location, method, ", ".join(flags))
        seed = int(
            np.random.SeedSequence([config.seed, int(pair["middle_scan_id"])]).generate_state(1)[0]
        )
        trials = perturbations(config.translation_m, config.yaw_deg, config.directions, seed)
        work = [(method, "local", trial.id, trial) for method in methods for trial in trials]
        work += [
            (method, "global", "fixed_pair", None)
            for method in config.arms
            if method not in LOCAL_TYPES
        ]
        for method, kind, trial_id, trial in work:
            path = record_dir / f"{method}__{trial_id}.json"
            if path.exists() and not (retry_failures and read_json(path)["status"] == "failed"):
                records.append(read_json(path))
                continue
            reference_method = method if kind == "local" else "plane_icp"
            reference, flags = references[reference_method], reliability[reference_method]
            initial = trial.matrix if trial else np.eye(4)
            coarse, attempt_start = None, time.perf_counter()
            try:
                if kind == "local":
                    if reference is not None and np.array_equal(initial, np.eye(4)):
                        result = reference
                    else:
                        result = local.align(method, initial)
                else:
                    if (location, method) in reused_coarse:
                        _, previous = reused_coarse[(location, method)]
                        if not previous.get("coarse_result"):
                            raise RegistrationFailure(
                                "Original coarse attempt failed; not retried: "
                                + previous.get("error", "no coarse pose"),
                                previous.get("failure_category", "algorithm_failure"),
                            )
                        coarse = Result(**previous["coarse_result"])
                        coarse.transform = np.asarray(coarse.transform)
                    else:
                        coarse_path = output / "coarse" / location / f"{method}.json"
                        if coarse_path.exists():
                            cached_coarse = read_json(coarse_path)
                            if cached_coarse["pair_sha256"] != pair["sha256"]:
                                raise ValueError("Cached coarse input changed")
                            if cached_coarse["status"] != "ok":
                                raise RegistrationFailure(
                                    cached_coarse["error"], cached_coarse["failure_category"]
                                )
                            coarse = Result(**cached_coarse["result"])
                            coarse.transform = np.asarray(coarse.transform)
                        else:
                            try:
                                coarse = (
                                    fpfh_registration(source, target, config, seed)
                                    if method == "fpfh"
                                    else learned_registration(
                                        prepared_root / pair["file"],
                                        config,
                                        seed,
                                        output / "learned" / location,
                                    )
                                )
                                write_json(
                                    coarse_path,
                                    {
                                        "status": "ok",
                                        "result": asdict(coarse),
                                        "pair_sha256": pair["sha256"],
                                    },
                                )
                            except Exception as coarse_error:
                                write_json(
                                    coarse_path,
                                    {
                                        "status": "failed",
                                        "error": str(coarse_error),
                                        "failure_category": getattr(
                                            coarse_error, "category", "technical_error"
                                        ),
                                        "pair_sha256": pair["sha256"],
                                    },
                                )
                                raise
                    result = local.align("plane_icp", coarse.transform)
                row = _record(
                    pair,
                    method,
                    kind,
                    trial_id,
                    result,
                    source,
                    tree,
                    config,
                    reference,
                    flags,
                    initial,
                    common_preprocessing_s,
                    coarse,
                    trial.translation_m if trial else None,
                    trial.yaw_deg if trial else None,
                    reference_fits[reference_method],
                )
            except Exception as error:
                LOG.error("%s %s %s: %s", location, method, trial_id, error)
                row = {
                    "location": location,
                    "method": method,
                    "kind": kind,
                    "trial_id": trial_id,
                    "status": "failed",
                    "error": str(error),
                    "failure_category": getattr(error, "category", "technical_error"),
                    "coarse_result": asdict(coarse) if coarse is not None else None,
                    "reference_reliable": not flags,
                    "reference_flags": flags,
                    "initial_transform": initial,
                    "pair_sha256": pair["sha256"],
                    "georeference_overlap": pair["reference_fit"]["overlap_1m"],
                    "reference_overlap": (
                        reference_fits[reference_method]["overlap_1m"]
                        if reference_fits[reference_method]
                        else None
                    ),
                    "translation_m": trial.translation_m if trial else None,
                    "yaw_deg": trial.yaw_deg if trial else None,
                    "success_1m_5deg": False,
                    "success_2m_10deg": False,
                    "total_s": common_preprocessing_s + time.perf_counter() - attempt_start,
                }
            row["attempt_wall_s"] = time.perf_counter() - attempt_start
            row["reused_zero_reference"] = bool(
                kind == "local" and np.array_equal(initial, np.eye(4)) and reference is not None
            )
            if (location, method) in reused_coarse:
                row["coarse_reused_from"] = str(reused_coarse[(location, method)][0].resolve())
            write_json(path, row)
            records.append(row)
        LOG.info(
            "%s complete: %d local trials/method; coarse arms once per location",
            location,
            len(trials),
        )
    write_json(
        output / "last_invocation.json",
        {
            "wall_s": time.perf_counter() - start_run,
            "records": len(records),
            "algorithm_failures": sum(row["status"] == "failed" for row in records),
        },
    )
    return records
