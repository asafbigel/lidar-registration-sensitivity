from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class LocalConfig:
    max_iterations: int = 50
    max_correspondence_distance_m: float = 3.0
    neighbors: int = 20
    threads: int = 4
    ndt_resolution_m: float = 3.0
    ndt_step_size: float = 10.0
    ndt_epsilon: float = 1e-6


@dataclass
class ReferenceConfig:
    min_overlap: float = 0.10
    min_inliers: int = 100
    max_translation_m: float = 2.0
    max_rotation_deg: float = 5.0
    max_hessian_condition: float = 1e12


@dataclass
class FPFHConfig:
    normal_radius_factor: float = 2.0
    feature_radius_factor: float = 5.0
    correspondence_factor: float = 2.0
    max_iterations: int = 50000
    confidence: float = 0.999


@dataclass
class LearnedConfig:
    repository: str = "third_party/GeoTransformer"
    checkpoint: str = "weights/geotransformer-kitti.pth.tar"
    python: str = ".venv/bin/python"
    timeout_s: int = 600
    point_limit: int = 1024
    attention_chunk_size: int = 0
    deterministic: bool = False
    neighbor_limits: list[int] = field(default_factory=lambda: [64] * 5)


@dataclass
class Config:
    dataset: str = "datasets/TUM_ALIGNED_DATASET_PER_SCAN"
    output: str = "outputs/primary"
    seed: int = 20261101
    locations: int = 25
    source_unit: str = "submap"
    shared_point_limit: int | None = None
    selection_manifest: str | None = None
    submap_length_m: float = 35.0
    voxel_size_m: float = 0.5
    crop_radius_m: float = 80.0
    prior_error_m: float = 0.0
    max_sensor_range_m: float = 60.0
    scan_spacing_m: float = 1.0
    max_route_jump_m: float = 10.0
    min_points: int = 200
    overlap_thresholds_m: list[float] = field(default_factory=lambda: [0.5, 1.0, 2.0])
    translation_m: list[float] = field(default_factory=lambda: [0, 1, 2, 5, 10])
    yaw_deg: list[float] = field(default_factory=lambda: [0, 2, 5, 10, 20])
    directions: int = 3
    arms: list[str] = field(
        default_factory=lambda: ["icp", "plane_icp", "gicp", "fpfh", "geotransformer"]
    )
    local: LocalConfig = field(default_factory=LocalConfig)
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)
    fpfh: FPFHConfig = field(default_factory=FPFHConfig)
    learned: LearnedConfig = field(default_factory=LearnedConfig)

    def validate(self):
        if self.source_unit not in {"submap", "paired_scan"}:
            raise ValueError("Unknown source_unit")
        if self.shared_point_limit is not None and self.shared_point_limit < self.min_points:
            raise ValueError("shared_point_limit below min_points")
        positive = [
            self.locations,
            self.submap_length_m if self.source_unit == "submap" else 1,
            self.voxel_size_m,
            self.crop_radius_m,
            self.max_sensor_range_m,
            self.max_route_jump_m,
            self.min_points,
            self.directions,
            self.local.max_iterations,
            self.local.max_correspondence_distance_m,
            self.local.neighbors,
            self.local.threads,
            self.fpfh.max_iterations,
            self.fpfh.normal_radius_factor,
            self.fpfh.feature_radius_factor,
            self.fpfh.correspondence_factor,
            self.learned.timeout_s,
            self.learned.point_limit,
            self.reference.min_inliers,
            self.reference.max_translation_m,
            self.reference.max_rotation_deg,
            self.reference.max_hessian_condition,
        ]
        if any(not math.isfinite(x) or x <= 0 for x in positive):
            raise ValueError(
                "Counts, distances, timeouts and tolerances must be positive and finite"
            )
        for values in ([self.scan_spacing_m, self.prior_error_m], self.translation_m, self.yaw_deg):
            if not values or any(not math.isfinite(x) or x < 0 for x in values):
                raise ValueError("Perturbations and scan/prior distances must be nonnegative")
        if not self.overlap_thresholds_m or any(
            not math.isfinite(x) or x <= 0 for x in self.overlap_thresholds_m
        ):
            raise ValueError("Overlap thresholds must be positive")
        if not 0 < self.fpfh.confidence < 1 or not 0 <= self.reference.min_overlap <= 1:
            raise ValueError("Invalid confidence or overlap fraction")
        allowed = {"icp", "plane_icp", "gicp", "vgicp", "ndt", "fpfh", "geotransformer"}
        if not self.arms or not set(self.arms) <= allowed or len(set(self.arms)) != len(self.arms):
            raise ValueError(f"Choose distinct arms from {sorted(allowed)}")
        if len(self.learned.neighbor_limits) != 5 or min(self.learned.neighbor_limits) <= 0:
            raise ValueError("KITTI GeoTransformer requires five positive neighbor limits")
        chunk_size = self.learned.attention_chunk_size
        if not isinstance(self.learned.deterministic, bool):
            raise ValueError("learned.deterministic must be a boolean")
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 0:
            raise ValueError("attention_chunk_size must be a nonnegative integer (0 = upstream)")
        if self.seed < 0 or self.min_points < self.local.neighbors:
            raise ValueError("Seed must be nonnegative; min_points must cover normal neighbors")
        return self

    def as_dict(self):
        return dataclasses.asdict(self)


def _merge(base: dict, extra: dict) -> dict:
    result = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def _read(path: Path, seen: frozenset[Path] = frozenset()) -> dict:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Cyclic config inheritance at {path}")
    with path.open() as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    parent = data.pop("extends", None)
    return _merge(_read(path.parent / parent, seen | {path}), data) if parent else data


def load_config(path: str | Path, overrides: dict | None = None) -> Config:
    data = _merge(_read(Path(path)), overrides or {})
    for key, cls in (
        ("local", LocalConfig),
        ("reference", ReferenceConfig),
        ("fpfh", FPFHConfig),
        ("learned", LearnedConfig),
    ):
        if key in data:
            data[key] = cls(**data[key])
    return Config(**data).validate()
