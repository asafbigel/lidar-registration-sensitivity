"""Add only PCL NDT to frozen local trials. The original tree is read-only."""

import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse, sys, json, hashlib, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "study/src"))
from lidar_study.config import Config, LocalConfig
from lidar_study.registration import LocalRegistration
from lidar_study.experiment import reference_flags
from lidar_study.geometry import pose_errors, fit_metrics, transform_points
from lidar_study.storage import file_hash, read_json, write_json, digest

VARIANTS = {
    "primary": {},
    "voxel1": {},
    "cap10k": {},
    "prior10": {},
    "resolution2": {"ndt_resolution_m": 2.0},
    "resolution4": {"ndt_resolution_m": 4.0},
    "step1": {"ndt_step_size": 1.0},
    "epsilon1e-4": {"ndt_epsilon": 1e-4},
}


def require(x, msg):
    if not x:
        raise ValueError(msg)


def jobs(e, out):
    slots = read_json(e / "schedule.json")
    for stage, delta in VARIANTS.items():
        for slot in slots:
            if stage != "primary" and len(slot["stages"]) == 1:
                continue
            i = slot["scan"]
            base = stage if stage in ("voxel1", "cap10k", "prior10") else "primary"
            old = e / "local" / base / (i + ".json")
            pair = e / "inputs" / base / (i + ".npz")
            yield dict(
                scan=i,
                stage=stage,
                base=base,
                params=asdict(LocalConfig(threads=1, **delta)),
                input_hash=file_hash(pair),
                original_hash=file_hash(old),
            )


def run(task):
    e, out, j = task
    i = j["scan"]
    stage = j["stage"]
    base = j["base"]
    dest = out / "local" / stage / (i + ".json")
    cache = out / "partial" / stage / i
    if dest.exists():
        require(read_json(dest)["job"] == j, "Existing result mismatch")
        return
    pair = e / "inputs" / base / (i + ".npz")
    old = e / "local" / base / (i + ".json")
    a = read_json(old)
    G = np.array(a["G"])
    M = a["methods"]
    require(
        file_hash(pair) == j["input_hash"] == a["input_sha256"]
        and file_hash(old) == j["original_hash"],
        "Input changed",
    )
    require(
        set(M) == {"icp", "plane_icp", "gicp", "vgicp"},
        "Expected original four methods",
    )
    rows = M["icp"]["rows"]
    require(
        len({r["id"] for r in rows}) == len(rows)
        and sum(r["reused_zero"] for r in rows) == 1,
        "Invalid grid",
    )
    for v in M.values():
        require(
            [(r["id"], r["init"]) for r in v["rows"]]
            == [(r["id"], r["init"]) for r in rows],
            "Unmatched starts",
        )
    with np.load(pair) as f:
        s, t = f["source"], f["target"]
    cfg = Config(local=LocalConfig(**j["params"]))
    tree = cKDTree(t)
    solver = LocalRegistration(s, t, cfg.local, 1.0 if base == "voxel1" else 0.5)

    def evaluate(key, X):
        path = cache / (key + ".json")
        if not path.exists():
            b = solver.align("ndt", X)
            fit = fit_metrics(transform_points(s, b.transform), tree)
            write_json(path, dict(job=digest(j), init=X, result=asdict(b), fit=fit))
        d = read_json(path)
        require(
            d["job"] == digest(j) and np.array_equal(d["init"], X), "Cache mismatch"
        )
        from lidar_study.registration import Result

        return Result(
            **{**d["result"], "transform": np.array(d["result"]["transform"])}
        ), d["fit"]

    ref, fit = evaluate("reference", G)
    flags = reference_flags(
        replace(ref, transform=np.linalg.solve(G, ref.transform)), fit, cfg
    )
    trials = []
    for r in rows:
        X = np.array(r["init"])
        if r["reused_zero"]:
            require(
                np.array_equal(X, G) or np.allclose(X, G, atol=1e-10, rtol=0),
                "Incorrect zero",
            )
            b, f = ref, fit
        else:
            b, f = evaluate(r["id"], X)
        trials.append(
            dict(
                **{
                    k: r[k] for k in ("id", "translation", "yaw", "init", "reused_zero")
                },
                result=asdict(b),
                fit=f,
                error=pose_errors(np.linalg.solve(ref.transform, b.transform)),
            )
        )
    method = dict(
        reference=asdict(ref),
        flags=flags,
        ref_fit=fit,
        ref_shift=pose_errors(np.linalg.solve(G, ref.transform)),
        rows=trials,
    )
    write_json(dest, dict(job=j, G=G, methods={"ndt": method}))
    print(time.strftime("%FT%T"), stage, i, len(trials), flags, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("extension", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    e = a.extension.resolve()
    out = a.out.resolve()
    require(not out.is_relative_to(e), "Choose separate output")
    js = list(jobs(e, out))
    require(len({(j["stage"], j["scan"]) for j in js}) == len(js), "Duplicate job")
    print(len(js), "site/settings. Only NDT will be evaluated.", flush=True)
    if not a.execute:
        return
    lib = Path(
        os.environ.get(
            "LIDAR_NDT_LIBRARY", ROOT / "study/native/ndt/build/libregistration_ndt.so"
        )
    )
    freeze = dict(
        jobs=js,
        bridge=file_hash(lib),
        sources={
            str(k.relative_to(ROOT)): file_hash(k)
            for k in [
                Path(__file__).resolve(),
                ROOT / "study/native/ndt/bridge.cpp",
                *[
                    ROOT / "study/src/lidar_study" / f
                    for f in (
                        "ndt.py",
                        "registration.py",
                        "geometry.py",
                        "experiment.py",
                        "config.py",
                    )
                ],
            ]
        },
        reference=asdict(Config().reference),
    )
    path = out / "plan.json"
    if path.exists():
        require(
            read_json(path) == freeze, "Changed plan or executable. Use a fresh output."
        )
    else:
        write_json(path, freeze)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for _ in pool.map(run, [(e, out, j) for j in js]):
            pass


if __name__ == "__main__":
    main()
