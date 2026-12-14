"""Adapter for metric, prepared source/target pairs. Research estimator sources stay unchanged."""

import sys, os, json, shutil, subprocess
from pathlib import Path
import numpy as np, pandas as pd
from build import ROOT, sha


def run(d, cfg, out):
    sys.path[:0] = [
        str(ROOT.parent / "study/final_evaluation/course_extension_20261125"),
        str(ROOT.parent / "study/src"),
    ]
    os.environ["PYTHONPATH"] = str(ROOT.parent / "study/src")
    import local_grid as lg, global_runs as gr, probe
    from lidar_study.geometry import pose_errors, validate_transform
    from lidar_study.learned_worker import CHECKPOINT_SHA256, UPSTREAM_COMMIT

    arms = cfg.get("arms", [])
    if len(set(arms)) != len(arms) or set(arms) - {
        "fpfh",
        "geo",
        "geo_plus",
        "fpfh_plus",
    }:
        raise ValueError("Invalid global arms")
    if any(k.startswith("geo") for k in arms):
        repo = Path(os.environ["GEO_REPO"]).resolve()
        weights = Path(os.environ["GEO_WEIGHTS"]).resolve()
        if (
            sha(weights) != CHECKPOINT_SHA256
            or subprocess.check_output(
                ["git", "-C", repo, "rev-parse", "HEAD"], text=True
            ).strip()
            != UPSTREAM_COMMIT
        ):
            raise ValueError("Geo revision or weight mismatch")
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Geo requires CUDA")
        original = gr.config

        def runtime(stage="primary"):
            c = original(stage)
            c.learned.repository = str(repo)
            c.learned.checkpoint = str(weights)
            c.learned.python = sys.executable
            return c

        gr.config = probe.config = runtime
    raw = out / "raw"
    tables = out / "tables"
    tables.mkdir()
    lg.ROOT = gr.ROOT = raw
    gr.SENS = set()
    for k in ["inputs", "labels"]:
        (raw / k / "primary").mkdir(parents=True)
    ids = []
    L = []
    C = []
    B = []
    R = []
    N = []
    F = []
    if not cfg.get("pairs"):
        raise ValueError("At least one prepared pair is required")
    shutil.copy2(ROOT.parent / "configs/settings.json", raw / "engine_settings.json")
    for entry in cfg["pairs"]:
        i = entry["scan"]
        if not (i.isascii() and i.isdigit() and len(i) == 5 and i not in ids):
            raise ValueError("Use unique five-digit scan IDs")
        ids.append(i)
        with np.load(d / entry["file"], allow_pickle=False) as z:
            G = np.asarray(z["G"], float)
            validate_transform(G)
            arrays = {k: np.asarray(z[k], float) for k in ["source", "target"]}
            for x in arrays.values():
                if (
                    x.ndim != 2
                    or x.shape[1] != 3
                    or not 20 <= len(x) <= 20000
                    or not np.isfinite(x).all()
                ):
                    raise ValueError(
                        "Expected 20 to 20000 finite metric XYZ points per prepared cloud"
                    )
        p = raw / "inputs/primary" / f"{i}.npz"
        np.savez_compressed(p, **arrays)
        (raw / "labels/primary" / f"{i}.json").write_text(
            json.dumps(dict(G=G.tolist(), sha256=sha(p)))
        )
    read = lambda p: json.loads(p.read_text())

    def err(A, X):
        return pose_errors(np.linalg.inv(A) @ np.asarray(X))

    def ok(A, X):
        return X is not None and err(A, X)["success_1m_5deg"]

    for i in ids:
        lg.run_site(
            (i, "primary"),
            [*lg.LOCAL_TYPES, "ndt"]
            if cfg.get("include_ndt", False)
            else lg.LOCAL_TYPES,
        )
        q = read(raw / "local/primary" / f"{i}.json")
        M = q["methods"]
        G = q["G"]
        P = M["plane_icp"]["reference"]["transform"]
        valid = not M["plane_icp"]["flags"]
        common = all(not v["flags"] for v in M.values())
        ov = q["geofit"]["overlap_1m"]
        for m, v in M.items():
            T = v["reference"]["transform"]
            eligible = not v["flags"]
            R.append(
                dict(
                    stage="primary",
                    scan=i,
                    method=m,
                    eligible=eligible,
                    flags="|".join(v["flags"]),
                    **err(G, T),
                )
            )
            for r in v["rows"]:
                if "failure" in r:
                    raise RuntimeError(f"Inspect local failure {i} {m} in {raw}")
                if r["reused_zero"]:
                    continue
                b = r["result"]
                X = b["transform"]
                e = err(T, X)
                key = dict(
                    stage="primary",
                    scan=i,
                    method=m,
                    trial=r["id"],
                    common=common,
                    eligible=eligible,
                    converged=b["converged"],
                )
                L.append(
                    dict(
                        **key,
                        translation=r["translation"],
                        yaw=r["yaw"],
                        georef_overlap=ov,
                        success=ok(T, X),
                        relaxed=e["success_2m_10deg"],
                        common_plane_success=ok(P, X),
                        solver_s=b["runtime_s"],
                        **e,
                        **r["fit"],
                    )
                )
                C.append(
                    dict(**key, own=ok(T, X), plane=ok(P, X), G=ok(G, X), valid=valid)
                )
        for arm in arms:
            gr.align_global(i, "primary", arm)
            root = raw / "global/primary" / i / arm
            dec = read(root / "decision.json")
            desc = read(root / "descriptor.json")
            if dec["status"] not in ("ok", "no_solution"):
                raise RuntimeError(f"Inspect {root}")
            if arm.startswith("geo"):
                pred = desc["result"]["details" if arm == "geo" else "prediction"]
                N.append(
                    dict(
                        stage="primary",
                        scan=i,
                        method=arm,
                        **{
                            k: pred[k]
                            for k in ["gpu", "peak_gpu_memory_bytes", "inference_s"]
                        },
                    )
                )
            for m, v in [(arm, dec)] + (
                [("normalized_native", dec["normalized_native"])]
                if arm == "geo_plus"
                else []
            ):
                if v["status"] not in ("ok", "no_solution"):
                    raise RuntimeError(f"Inspect {root}")
                x = v.get("result", {})
                X = x.get("transform")
                c = x.get("candidates", [])
                if any(t["status"] != "ok" for t in c):
                    raise RuntimeError(f"Inspect candidate failures in {root}")
                first = c[0]["coarse_transform"] if c else x.get("coarse")
                B.append(
                    dict(
                        stage="primary",
                        scan=i,
                        method=m,
                        valid=valid,
                        accepted=X is not None,
                        plane=ok(P, X),
                        G=ok(G, X),
                        calls=len(c) or int(X is not None),
                        seconds=desc.get("wall_s", 0) + v["wall_s"],
                        status=x.get("quality", {}).get("status", v["status"]),
                    )
                )
                if valid:
                    F.append(
                        dict(
                            scan=i,
                            method=m,
                            first_plane=ok(P, first),
                            final_plane=ok(P, X),
                            first_G=ok(G, first),
                            final_G=ok(G, X),
                        )
                    )
    for name, rows in [
        ("local_trials", L),
        ("local_checks", C),
        ("global_checks", B),
        ("reference_quality", R),
        ("network_calls", N),
        ("before_after", F),
    ]:
        if rows:
            pd.DataFrame(rows).to_csv(tables / (name + ".csv"), index=False)
    # Denominators are conditional on the explicitly named reference.
    l = pd.DataFrame(L)
    c = pd.DataFrame(C)
    if cfg.get("include_ndt", False):
        four = c[c.method != "ndt"].copy()
        four = four[four.groupby("scan").eligible.transform("all")]
        rows = []
        for cohort, frame in [("original_four", four), ("paired_five", c[c.common])]:
            for method, v in frame.groupby("method"):
                rows.append(
                    dict(
                        cohort=cohort,
                        method=method,
                        sites=v.scan.nunique(),
                        n=len(v),
                        own=v.own.sum(),
                        plane=v.plane.sum(),
                        G=v.G.sum(),
                        converged=v.converged.sum(),
                    )
                )
        pd.DataFrame(rows).to_csv(tables / "cohorts.csv", index=False)
    l[l.eligible].groupby(["stage", "method"]).agg(
        n=("success", "size"),
        sites=("scan", "nunique"),
        success=("success", "sum"),
        relaxed=("relaxed", "sum"),
        rate=("success", "mean"),
        median_solver_s=("solver_s", "median"),
    ).to_csv(tables / "local_summary.csv")
    l[l.eligible].groupby(["stage", "method", "translation", "yaw"]).agg(
        n=("success", "size"),
        sites=("scan", "nunique"),
        success=("success", "sum"),
        rate=("success", "mean"),
    ).to_csv(tables / "local_grid.csv")
    c[c.common].groupby(["stage", "method"]).agg(
        n=("own", "size"),
        sites=("scan", "nunique"),
        own_ref_success=("own", "sum"),
        shared_plane_ref_success=("plane", "sum"),
    ).to_csv(tables / "matched_local.csv")
    if B:
        g = pd.DataFrame(B)
        g[g.valid].groupby(["stage", "method"]).agg(
            eligible=("scan", "size"),
            returned=("accepted", "sum"),
            success=("plane", "sum"),
            georef=("G", "sum"),
            rate=("plane", "mean"),
        ).to_csv(tables / "global_summary.csv")
