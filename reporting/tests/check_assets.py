"""Check an exported Munich results report against frozen tables and saved geometry."""

import argparse
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def csv(path):
    return pd.read_csv(path, dtype={"scan": str}, float_precision="round_trip")


def verify(out, dataset, extension):
    assets = out / "report_assets"
    rows = json.loads((assets / "manifest.json").read_text())["files"]
    actual = {str(p.relative_to(assets)) for p in assets.rglob("*") if p.is_file()}
    assert {r["file"] for r in rows} == actual - {"manifest.json"}
    assert len(rows) == len(actual) - 1
    for row in rows:
        p = assets / row["file"]
        assert digest(p) == row["sha256"]
        assert all(
            row[k]
            for k in ("source", "sample", "units", "reference", "settings", "purpose")
        )
        if p.suffix == ".svg":
            assert ET.parse(p).getroot().tag.endswith("svg")
        elif p.suffix == ".pdf":
            info = subprocess.check_output(["pdfinfo", str(p)], text=True)
            assert "1" == next(
                s.split()[-1] for s in info.splitlines() if s.startswith("Pages:")
            )
        elif p.suffix == ".png":
            with Image.open(p) as im:
                assert min(im.info["dpi"]) > 299
                im.verify()
        elif p.suffix == ".csv":
            assert len(csv(p)) > 0
        elif p.suffix == ".tex":
            s = p.read_text()
            assert s.count(r"\begin{longtable}") == s.count(r"\end{longtable}") > 0
        elif p.suffix == ".md":
            assert len(p.read_text().strip()) > 20

    original = sorted((dataset / "tables").glob("*.csv"))
    for p in original:
        assert p.read_bytes() == (out / "tables" / p.name).read_bytes(), p.name
    sums = json.loads((extension / "ARTIFACTS_SHA256.json").read_text())["files"]
    checked = [
        k
        for k in sums
        if k.startswith(("tables/", "local/", "inputs/", "labels/"))
        or (k.startswith("global/") and k.endswith("/decision.json"))
    ]
    for k in checked:
        assert digest(extension / k) == sums[k], k
    print(
        f"Verified {len(rows)} manifest entries, {len(original)} original report input CSVs and {len(checked)} frozen archive hashes."
    )
    raw = csv(dataset / "tables/local_trials.csv").query("stage=='primary' and common")
    global_ = csv(dataset / "tables/global_checks.csv").query(
        "stage=='primary' and valid"
    )
    assert not global_.duplicated(["method", "scan"]).any()
    groups = global_.query("plane").groupby("method").scan.agg(set)
    for row in csv(assets / "tables/failed_start_rescue.csv").itertuples():
        local = raw[raw.method == row.local]
        if row.offset != "All":
            local = local[local.translation == float(row.offset.split()[0])]
        misses = local[~local.common_plane_success].groupby("scan").size()
        saved = sum(
            n for sid, n in misses.items() if sid in groups.get(row.coarse, set())
        )
        assert (row.starts, row.misses, row.potential_rescues) == (
            len(local),
            misses.sum(),
            saved,
        )
        np.testing.assert_allclose(
            row.oracle_fraction, 1 - (row.misses - saved) / len(local)
        )
    for row in csv(assets / "tables/local_results.csv").itertuples():
        d = raw[raw.method == row.method]
        assert (row.sites, row.starts, row.own, row.plane, row.relaxed_own) == (
            d.scan.nunique(),
            len(d),
            d.success.sum(),
            d.common_plane_success.sum(),
            d.relaxed.sum(),
        )
        np.testing.assert_allclose(
            [
                row.median_translation_own_m,
                row.median_abs_yaw_own_deg,
                row.median_ms,
                row.p90_ms,
            ],
            [
                d.translation_error_m.median(),
                d.yaw_error_deg.abs().median(),
                1000 * d.solver_s.median(),
                1000 * d.solver_s.quantile(0.9),
            ],
        )
        for key, field in [
            ("yaw_cdf", d.yaw_error_deg.abs()),
            ("errors", d.translation_error_m),
        ]:
            curve = csv(assets / "figures" / (key + ".csv")).query(
                "method==@row.method"
            )
            np.testing.assert_allclose(curve.iloc[:, 1], np.sort(field))
            np.testing.assert_allclose(
                curve.fraction, np.arange(1, len(d) + 1) / len(d)
            )
    geometries = json.loads(
        (assets / "point_cloud_examples/selection.json").read_text()
    )
    count = 0
    for case in geometries:
        sid = case["scan"]
        path = f"inputs/primary/{sid}.npz"
        assert (
            case["pair_hash"] == sums[path]
            and case["pose_hash"] == sums[f"local/primary/{sid}.json"]
        )
        for method, sha in case.get("decision_hashes", {}).items():
            assert sha == sums[f"global/primary/{sid}/{method}/decision.json"]
        plot = csv(assets / "point_cloud_examples" / (case["key"] + ".csv"))
        with np.load(extension / path, allow_pickle=False) as clouds:
            for panel in case["panels"]:
                for sensor, field in [("MLS", "source"), ("ALS", "target")]:
                    if panel["clouds"] not in ("both", sensor):
                        continue
                    a = clouds[field]
                    ids = np.sort(
                        np.random.default_rng(2601).choice(
                            len(a), min(4500, len(a)), replace=False
                        )
                    )
                    xyz = np.c_[a[ids], np.ones(len(ids))]
                    if sensor == "MLS":
                        xyz = xyz @ np.asarray(panel["pose"]).T
                    x, y, z = xyz[:, :3].T
                    az, el = np.deg2rad([32, 30])
                    for view, u, v in [
                        ("Plan", x, y),
                        (
                            "Oblique",
                            x * np.cos(az) + y * np.sin(az),
                            (-x * np.sin(az) + y * np.cos(az)) * np.sin(el)
                            + z * np.cos(el),
                        ),
                    ]:
                        group = plot[
                            (plot.panel == panel["name"])
                            & (plot.view == view)
                            & (plot.cloud == sensor)
                        ].sort_values("sample_index")
                        np.testing.assert_allclose(
                            group[["horizontal_m", "vertical_m"]],
                            np.column_stack((u, v)),
                            atol=1e-8,
                        )
                        count += len(group)
    print(
        f"Verified projected coordinates of {count:,} displayed points, all rescue denominators and numerators, four local summaries and both empirical error curves."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("report", "dataset", "extension"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    verify(args.report, args.dataset, args.extension)
