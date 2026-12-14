"""Draw saved source-to-crop poses from an authorized archive. No solver is used."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

COLORS = {"MLS": "#bd491f", "ALS": "#24778b"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(T, X):
    delta = np.linalg.solve(T, X)
    return float(np.linalg.norm(delta[:3, 3])), float(
        abs(np.degrees(np.arctan2(delta[1, 0], delta[0, 0])))
    )


def select(local, global_):
    # Rank sites first so the many starts at one location cannot change the median.
    sites = local.groupby("scan").georef_overlap.first()
    pool = local.query(
        "method=='plane_icp' and translation>=5 and common_plane_success and converged"
    ).copy()
    pool["distance_to_median"] = (pool.scan.map(sites) - sites.median()).abs()
    a = pool.sort_values(
        ["distance_to_median", "scan", "translation", "yaw", "trial"]
    ).iloc[0]
    keys = ["scan", "trial"]
    contrast = local.query(
        "method=='gicp' and common_plane_success and converged"
    ).merge(
        local.query("method=='icp' and not common_plane_success")[keys],
        on=keys,
        validate="one_to_one",
    )
    rescued = global_.query("method=='fpfh_plus' and plane").scan
    wrong = global_.query("method=='geo' and accepted and not plane").scan
    b = (
        contrast[contrast.scan.isin(rescued) & contrast.scan.isin(wrong)]
        .sort_values(
            ["translation", "yaw", "scan", "trial"],
            ascending=[False, False, True, True],
        )
        .iloc[0]
    )
    c = (
        local.query("method=='icp' and converged and not common_plane_success")
        .sort_values(["scan", "translation", "yaw", "trial"])
        .iloc[0]
    )
    return [
        (
            a,
            "geometry_sequence",
            "Among the sites where plane ICP converged and recovered from an offset of at least 5 m, we chose the site closest to the median initial overlap of the shared cohort. We broke ties by scan ID, offset, yaw, and trial.",
        ),
        (
            b,
            "geometry_method_contrast",
            "GICP and FPFH Plus recovered the pose. Point ICP and native GeoTransformer missed. Among cases with these outcomes, we selected the largest initial displacement, then the largest yaw. The lowest scan and trial IDs broke any remaining ties.",
        ),
        (
            c,
            "geometry_converged_miss",
            "We selected the first case where point ICP converged but missed the recovery threshold, sorting by scan ID, translation, yaw, and trial ID.",
        ),
    ]


def collect(root, local, global_):
    packs = []
    for row, key, rule in select(local, global_):
        i = row.scan
        lp = root / "local/primary" / f"{i}.json"
        src = root / "inputs/primary" / f"{i}.npz"
        saved = json.loads(lp.read_text())
        assert digest(src) == saved["input_sha256"]
        ref = saved["methods"]["plane_icp"]["reference"]["transform"]
        records = {
            m: next(r for r in v["rows"] if r["id"] == row.trial)
            for m, v in saved["methods"].items()
        }
        init = records["icp"]["init"]
        assert all(r["init"] == init for r in records.values())
        with np.load(src, allow_pickle=False) as arrays:

            def sample(k):
                a = arrays[k]
                idx = np.sort(
                    np.random.default_rng(2601).choice(
                        len(a), min(len(a), 4500), replace=False
                    )
                )
                return a[idx].tolist()

            data = {k: sample(k) for k in ("source", "target")}
        data.update(
            key=key,
            scan=i,
            trial=row.trial,
            translation=float(row.translation),
            yaw=float(row.yaw),
            rule=rule,
            pair_hash=digest(src),
            pose_hash=digest(lp),
            G=saved["G"],
            reference=ref,
            init=init,
            panels=[],
            metrics=[],
        )

        def panel(name, T, clouds="both"):
            data["panels"].append(dict(name=name, pose=T, clouds=clouds))

        def endpoint(method, coarse=False):
            if coarse:
                path = root / f"global/primary/{i}/{method}/decision.json"
                decision = json.loads(path.read_text())["result"]
                x = decision["transform"]
                flag = None
                data.setdefault("decision_hashes", {})[method] = digest(path)
                expected = bool(
                    global_.query("scan==@i and method==@method").iloc[0].plane
                )
                proposal = (
                    decision.get("coarse")
                    if method == "geo"
                    else decision["candidates"][0]["coarse_transform"]
                )
                start = "First coarse proposal"
                d0, y0 = relative(ref, proposal)
            else:
                r = records[method]
                x = r["result"]["transform"]
                flag = r["result"]["converged"]
                expected = bool(
                    local[
                        (local.scan == i)
                        & (local.trial == row.trial)
                        & (local.method == method)
                    ]
                    .iloc[0]
                    .common_plane_success
                )
                start = "Perturbed G"
                d0, y0 = relative(ref, init)
            d, y = relative(ref, x)
            assert expected == (d < 1 and y < 5)
            name = {
                "icp": "Point ICP",
                "plane_icp": "Plane ICP",
                "gicp": "GICP",
                "geo": "Geo native",
                "fpfh_plus": "FPFH Plus",
            }[method]
            panel(name + (" · recovered" if expected else " · miss"), x)
            data["metrics"].append(
                dict(
                    scan=i,
                    trial="fixed pair" if coarse else row.trial,
                    method=name,
                    injected_m=None if coarse else float(row.translation),
                    injected_deg=None if coarse else float(row.yaw),
                    start=start,
                    start_error_m=d0,
                    start_abs_yaw_deg=y0,
                    final_error_m=d,
                    final_abs_yaw_deg=y,
                    strict_plane=expected,
                    converged=flag,
                )
            )

        if key == "geometry_sequence":
            panel("Ground MLS", ref, "MLS")
            panel("Airborne ALS", ref, "ALS")
            panel("Plane reference", ref)
            panel("Injected start", init)
            endpoint("plane_icp")
        elif key == "geometry_method_contrast":
            panel("Common plane reference", ref)
            endpoint("icp")
            endpoint("gicp")
            endpoint("fpfh_plus", True)
            endpoint("geo", True)
        else:
            panel("Common plane reference", ref)
            panel("Injected start", init)
            endpoint("icp")
        packs.append(data)
    return packs


def draw(pack):
    panels = pack["panels"]
    n = len(panels)
    f, axes = plt.subplots(
        2, n, figsize=(2.65 * n, 5.7), squeeze=False, layout="constrained"
    )
    xyz = np.asarray(pack["source"])
    als = np.asarray(pack["target"])
    a, e = np.radians([32, 30])
    projections = [
        np.array([[1, 0, 0], [0, 1, 0]]),
        np.array(
            [
                [np.cos(a), np.sin(a), 0],
                [-np.sin(a) * np.sin(e), np.cos(a) * np.sin(e), np.cos(e)],
            ]
        ),
    ]
    frames = []
    for rid, (view, B) in enumerate(zip(["Plan", "Oblique"], projections)):
        coords = []
        for cid, p in enumerate(panels):
            T = np.asarray(p["pose"])
            clouds = {"ALS": als, "MLS": xyz @ T[:3, :3].T + T[:3, 3]}
            ax = axes[rid, cid]
            for sensor, points in clouds.items():
                if p["clouds"] not in ("both", sensor):
                    continue
                uv = points @ B.T
                coords.append(uv)
                ax.scatter(
                    *uv.T,
                    s=1.05 if sensor == "MLS" else 0.85,
                    color=COLORS[sensor],
                    linewidths=0,
                    alpha=0.84,
                )
                frames.append(
                    pd.DataFrame(
                        dict(
                            scan=pack["scan"],
                            panel=p["name"],
                            view=view,
                            cloud=sensor,
                            sample_index=np.arange(len(uv)),
                            horizontal_m=uv[:, 0],
                            vertical_m=uv[:, 1],
                        )
                    )
                )
            if not rid:
                ax.set_title(p["name"], fontsize=10)
            if not cid:
                ax.set_ylabel(view + " (m)", fontsize=9)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
        pts = np.concatenate(coords)
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        centre = (lo + hi) / 2
        if rid == 0:
            # A single physical scale covers every pose in both projections.
            all3 = np.concatenate(
                [als]
                + [
                    xyz @ np.asarray(p["pose"])[:3, :3].T + np.asarray(p["pose"])[:3, 3]
                    for p in panels
                ]
            )
            span = (
                max(np.ptp(all3 @ proj.T, axis=0).max() for proj in projections) * 1.04
            )
        for ax in axes[rid]:
            ax.set(
                xlim=(centre[0] - span / 2, centre[0] + span / 2),
                ylim=(centre[1] - span / 2, centre[1] + span / 2),
            )
    f.suptitle(f"Scan {pack['scan']}   ·   MLS in rust   /   ALS in blue", fontsize=14)
    f.supxlabel(
        "Horizontal projected coordinate (m) · identical scale across panels",
        fontsize=9,
    )
    return f, pd.concat(frames, ignore_index=True)


def validate_examples(packs, local, global_):
    chosen = select(local, global_)
    if len(packs) != len(chosen):
        raise ValueError("Incomplete example bundle")
    for p, (row, key, rule) in zip(packs, chosen):
        if (p["scan"], p["trial"], p["key"]) != (row.scan, row.trial, key):
            raise ValueError("Selected examples do not match the input tables")
        for arr in ("source", "target"):
            a = np.asarray(p[arr])
            assert a.ndim == 2 and a.shape[1] == 3 and np.isfinite(a).all()
        for m in p["metrics"]:
            coarse = m["trial"] == "fixed pair"
            name = {
                "Plane ICP": "plane_icp",
                "Point ICP": "icp",
                "GICP": "gicp",
                "FPFH Plus": "fpfh_plus",
                "Geo native": "geo",
            }[m["method"]]
            v = global_ if coarse else local
            v = v[(v.scan == p["scan"]) & (v.method == name)]
            if not coarse:
                v = v[v.trial == p["trial"]]
            assert len(v) == 1 and bool(v.iloc[0].plane) == m["strict_plane"]


if __name__ == "__main__":
    import argparse, gzip
    from result_material import prepare

    parser = argparse.ArgumentParser(
        description="Create the optional private display sample from archived results."
    )
    parser.add_argument("extension", type=Path)
    parser.add_argument("tables", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    h, g, _ = prepare(args.tables, {})
    packs = collect(args.extension, h, g)
    validate_examples(packs, h, g)
    with args.cache.open("xb") as f:
        f.write(
            gzip.compress(json.dumps(packs, separators=(",", ":")).encode(), mtime=0)
        )
