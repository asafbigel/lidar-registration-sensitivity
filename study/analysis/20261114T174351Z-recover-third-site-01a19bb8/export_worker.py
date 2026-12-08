"""Isolated inference adapter for the pinned upstream KITTI model; no retraining."""

from __future__ import annotations

import importlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

UPSTREAM_COMMIT = "e7a135af4c318ff3b8d7f6c963df094d7e4ea540"
CHECKPOINT_SHA256 = "39cd6a01de6430c656eb8c9d67997f334f0a38c446dd8884b16a654e2b233237"


def main(request_path: str):
    import numpy as np
    import torch

    from lidar_study.geometry import validate_transform
    from lidar_study.storage import file_hash, write_json

    request = json.loads(Path(request_path).read_text())
    repository = Path(request["repository"])
    revision = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if revision != UPSTREAM_COMMIT:
        raise ValueError(f"Expected upstream revision {UPSTREAM_COMMIT}, got {revision}")
    checksum = file_hash(Path(request["checkpoint"]))
    if checksum != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint does not match the official pinned KITTI weights")
    if not torch.cuda.is_available():
        raise RuntimeError("The upstream GeoTransformer model requires a CUDA GPU")
    experiment = (
        repository / "experiments/geotransformer.kitti.stage5.gse.k3.max.oacl.stage2.sinkhorn"
    )
    sys.path[:0] = [str(experiment), str(repository)]
    from geotransformer.utils.data import registration_collate_fn_stack_mode
    from geotransformer.utils.torch import to_cuda

    config_module = importlib.import_module("config")
    model_module = importlib.import_module("model")

    def no_reference_correspondences(ref_nodes, *args, **kwargs):
        # Upstream computes unused GT diagnostics even in eval(). Disable that branch,
        # so inference cannot depend on reference transforms or evaluation labels.
        return (
            torch.empty((0, 2), dtype=torch.long, device=ref_nodes.device),
            torch.empty((0,), dtype=ref_nodes.dtype, device=ref_nodes.device),
        )

    model_module.get_node_correspondences = no_reference_correspondences
    seed = request["seed"]
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    deterministic = request.get("deterministic", False)
    if not isinstance(deterministic, bool):
        raise ValueError("deterministic must be a boolean")
    torch.use_deterministic_algorithms(deterministic, warn_only=False)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    with np.load(request["pair"], allow_pickle=False) as pair:
        source, target = pair["source"], pair["target"]
    input_counts = [len(source), len(target)]
    limited = []
    for cloud in (source, target):
        if len(cloud) > request["point_limit"]:
            cloud = cloud[np.sort(rng.choice(len(cloud), request["point_limit"], replace=False))]
        limited.append(np.asarray(cloud, dtype=np.float32))
    source, target = limited
    cfg = config_module.make_cfg()
    data = registration_collate_fn_stack_mode(
        [
            {
                "src_points": source,
                "ref_points": target,
                "src_feats": np.ones((len(source), 1), dtype=np.float32),
                "ref_feats": np.ones((len(target), 1), dtype=np.float32),
                "transform": np.eye(4, dtype=np.float32),  # Unused diagnostic API field.
            }
        ],
        cfg.backbone.num_stages,
        cfg.backbone.init_voxel_size,
        cfg.backbone.init_radius,
        request["neighbor_limits"],
    )
    preprocessing_s = time.perf_counter() - start
    valid_neighbors = (data["neighbors"][0] < len(data["points"][0])).sum(dim=1)
    ref_count = int(data["lengths"][0][0])
    neighbor_groups = (valid_neighbors[:ref_count], valid_neighbors[ref_count:])
    neighbor_statistics = [
        {
            "mean": float(counts.float().mean()),
            "singleton_fraction": float((counts <= 1).float().mean()),
        }
        for counts in neighbor_groups
    ]
    start = time.perf_counter()
    model = model_module.create_model(cfg).cuda().eval()
    snapshot = torch.load(request["checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(snapshot["model"], strict=True)
    chunk_size = request.get("attention_chunk_size", 0)
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 0:
        raise ValueError("attention_chunk_size must be a nonnegative integer")
    if chunk_size:
        from lidar_study.geo_memory import ChunkedGeometricTransformer

        model.transformer = ChunkedGeometricTransformer(model.transformer, chunk_size).eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - start
    start = time.perf_counter()
    hierarchy_points = [lengths.tolist() for lengths in data["lengths"]]
    data = to_cuda(data)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        prediction = model(data)
    torch.cuda.synchronize()
    inference_s = time.perf_counter() - start
    transform = validate_transform(prediction["estimated_transform"].detach().cpu().numpy())
    if request.get("export_correspondences"):
        np.savez_compressed(request["export_correspondences"], **{
            key: prediction[key].detach().cpu().numpy()
            for key in ("src_corr_points", "ref_corr_points", "corr_scores")
        })
    write_json(
        Path(request["output"]),
        {
            "transform": transform,
            "correspondences": len(prediction["corr_scores"]),
            "preprocessing_s": preprocessing_s,
            "model_load_s": load_s,
            "inference_s": inference_s,
            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "attention_chunk_size": chunk_size,
            "hierarchy_points_ref_src": hierarchy_points,
            "first_stage_neighbors_ref_src": neighbor_statistics,
            "precision": "float32; TF32 disabled",
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "torch_threads": torch.get_num_threads(),
            "input_points": input_counts,
            "model_points": [len(source), len(target)],
            "neighbor_limits": request["neighbor_limits"],
            "model_voxel_m": cfg.backbone.init_voxel_size,
            "checkpoint_sha256": checksum,
            "upstream_commit": revision,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            "training": False,
            "reference_correspondences_disabled": True,
            "seed": seed,
        },
    )


if __name__ == "__main__":
    main(sys.argv[1])
