"""Convert a trusted Munich core archive to the same report input format, without registration."""

import argparse, json, os, sys, shutil, subprocess
from pathlib import Path
import pandas as pd
from build import ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("workspace", type=Path)
    a = p.parse_args()
    dest = a.workspace.resolve()
    base = a.archive.resolve()
    if dest.is_relative_to(base) or dest.is_relative_to(ROOT.parent):
        p.error("Choose a separate fresh workspace")
    dest.mkdir(parents=True, exist_ok=False)
    e = base / "study/final_evaluation/course_extension_20261125"
    env = dict(
        os.environ,
        LIDAR_ARCHIVE=str(base),
        PYTHONPATH=str(ROOT.parent / "study/src"),
        MPLBACKEND="Agg",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    for script, args in [
        ("replay.py", [dest / "replay"]),
        ("review.py", [e, dest / "checks"]),
        ("export_tables.py", [e, dest / "extra"]),
    ]:
        subprocess.run(
            [sys.executable, str(ROOT.parent / script), *args], env=env, check=True
        )
    assemble(
        e,
        dest / "replay/study/final_evaluation/reanalysis",
        dest / "checks",
        dest / "extra",
        dest / "input",
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "build.py"),
            str(dest / "input"),
            "--out",
            str(dest / "report"),
        ],
        env=env,
        check=True,
    )


def assemble(e, replay, checks, extra, folder):
    read = lambda f: json.loads(f.read_text())
    t = folder / "tables"
    folder.mkdir()
    shutil.copytree(replay / "tables", t)
    shutil.copy2(ROOT / "munich.json", folder / "dataset.json")
    for k in ["failure_examples.json", "geography.json"]:
        shutil.copy2(replay / k, folder / k)
    for source in [checks, extra]:
        for f in source.glob("*.csv"):
            shutil.copy2(f, t / f.name)
    sites = read(e / "sites.json")["sites"]
    pd.DataFrame(
        [
            dict(
                scan=v["scan"],
                east=v["xy"][0],
                north=v["xy"][1],
                prior_east=v["prior"][0],
                prior_north=v["prior"][1],
                split=v["split"],
            )
            for v in sites
        ]
    ).to_csv(t / "site_map.csv", index=False)
    # Score first native proposal or first screened Plus mode against both references.
    from scipy.spatial.transform import Rotation
    import numpy as np

    def ok(a, x):
        if x is None:
            return False
        b = np.linalg.solve(a, x)
        return (
            np.linalg.norm(b[:3, 3]) < 1
            and abs(Rotation.from_matrix(b[:3, :3]).as_euler("ZYX", degrees=True)[0])
            < 5
        )

    rows = []
    for v in sites:
        i = v["scan"]
        q = read(e / "local/primary" / f"{i}.json")
        m = q["methods"]["plane_icp"]
        if m["flags"]:
            continue
        p = m["reference"]["transform"]
        for k in ["fpfh", "geo", "fpfh_plus", "geo_plus", "normalized_native"]:
            z = read(
                e
                / "global/primary"
                / i
                / ("geo_plus" if k == "normalized_native" else k)
                / "decision.json"
            )
            x = (z["normalized_native"] if k == "normalized_native" else z).get(
                "result", {}
            )
            first = (
                x["candidates"][0]["coarse_transform"]
                if x.get("candidates")
                else x.get("coarse")
            )
            last = x.get("transform")
            rows.append(
                dict(
                    scan=i,
                    method=k,
                    first_plane=ok(p, first),
                    final_plane=ok(p, last),
                    first_G=ok(q["G"], first),
                    final_G=ok(q["G"], last),
                )
            )
    pd.DataFrame(rows).to_csv(t / "before_after.csv", index=False)


if __name__ == "__main__":
    main()
