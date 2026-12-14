"""Compare the revised report against the archived four-method numerical exports."""

import base64, hashlib, io, json, re, sys, zipfile
from pathlib import Path
import pandas as pd

old, new = map(Path, sys.argv[1:3])


def frame(d, k):
    return pd.read_csv(
        d / "tables" / (k + ".csv"),
        dtype={"scan": str},
        float_precision="round_trip",
        low_memory=False,
    )


assert (new / "summary.json").is_file()
summary = json.loads((new / "summary.json").read_text())
assert (
    summary["total_trials"],
    summary["primary_trials"],
    summary["shared_sites"],
    summary["starts_per_method"],
) == (19424, 8624, 20, 1344)
for path in (old / "tables").glob("*.csv"):
    key = path.stem
    a = frame(old, key)
    b = frame(new, key)
    if key == "report_stopping":
        r = frame(new, "report_references").set_index("method")
        counts = b.set_index("method")
        assert counts.sum(axis=1).eq(r.n).all()
        assert (counts.iloc[:, 0] == r.joint).all() and (
            counts.iloc[:, :2].sum(axis=1) == r.own
        ).all()
        assert (counts.iloc[:, 0] + counts.iloc[:, 2] == r.converged).all()
    elif key == "report_settings":
        cols = dict(
            zip(
                [
                    "Point limit · 10,000",
                    "Crop center · extra 10 m",
                    "Sampling voxel · 1 m",
                    "Correspondence gate · 1.5 m",
                    "Correspondence gate · 6 m",
                ],
                ["cap10k", "prior10", "voxel1", "gate1.5", "gate6"],
            )
        )
        cols["Crop centre · extra 10 m"] = "prior10"  # Earlier English edition
        b.stage = b.stage.map(cols)
        pd.testing.assert_frame_equal(a, b[a.columns], check_exact=True)
    else:
        pd.testing.assert_frame_equal(a, b, check_exact=True)
l = frame(new, "local_trials")
p = l[l.stage == "primary"]
assert len(l) == 19424 and p.scan.nunique() == 32 and p[p.common].scan.nunique() == 20
assert p[p.common].groupby("method").common_plane_success.sum().to_dict() == dict(
    icp=523, plane_icp=700, gicp=692, vgicp=247
)
checked = 0
html = (new / "index.html").read_text()
for name, payload in re.findall(
    r'download="([^"]+\.csv)" href="data:text/csv;base64,([^"]+)"', html
):
    assert (
        base64.b64decode(payload) == (new / "tables" / ("report_" + name)).read_bytes()
    )
    checked += 1
assert checked == len(summary["chapters"])
z = zipfile.ZipFile(
    io.BytesIO(
        base64.b64decode(
            re.search('href="data:application/zip;base64,([^"]+)', html)[1]
        )
    )
)
assert set(z.namelist()) == {p.name for p in (new / "tables").glob("*.csv")}
assert all(z.read(k) == (new / "tables" / k).read_bytes() for k in z.namelist())
print(
    f"PASS all {len(list((old / 'tables').glob('*.csv')))} historical CSV comparisons, cohort and reference totals, {checked} figure downloads and {len(z.namelist())} ZIP tables"
)
