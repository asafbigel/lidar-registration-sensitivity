"""Recompute fit, pose metrics and eligibility from archived matrices, without alignment."""

from ndt_extension import (
    jobs,
    read_json,
    require,
    Config,
    reference_flags,
    fit_metrics,
    transform_points,
    pose_errors,
)
from lidar_study.geometry import validate_transform
from lidar_study.registration import Result
from scipy.spatial import cKDTree
from pathlib import Path
import numpy as np, sys


def verify(args):
    e, run, j = args
    with np.load(e / "inputs" / j["base"] / (j["scan"] + ".npz")) as f:
        s, t = f["source"], f["target"]
    tree = cKDTree(t)
    d = read_json(run / "local" / j["stage"] / (j["scan"] + ".json"))
    m = d["methods"]["ndt"]
    ref = Result(**m["reference"])
    T = ref.transform
    ref.transform = np.linalg.solve(d["G"], T)
    require(reference_flags(ref, m["ref_fit"], Config()) == m["flags"], "flags")
    for r in m["rows"]:
        X = validate_transform(r["result"]["transform"])
        for stored, new in [
            (r["fit"], fit_metrics(transform_points(s, X), tree)),
            (r["error"], pose_errors(np.linalg.solve(T, X))),
        ]:
            require(
                stored.keys() == new.keys()
                and all(
                    np.isclose(stored[k], new[k], atol=1e-9, rtol=1e-9, equal_nan=True)
                    for k in new
                ),
                "metric mismatch " + str(j),
            )
        if r["reused_zero"]:
            require(r["fit"] == m["ref_fit"], "zero fit")
    return len(m["rows"])


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    e, run = map(Path, sys.argv[1:])
    with ProcessPoolExecutor(max_workers=4) as pool:
        counts = list(pool.map(verify, [(e, run, j) for j in jobs(e, run)]))
    print(
        len(counts),
        "references and",
        sum(counts) - len(counts),
        "nonzero trials verified",
    )
