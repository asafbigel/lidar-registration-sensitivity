"""Check the frozen Munich extension and preservation of every historical local row."""

from pathlib import Path
import sys
import pandas as pd

old, new = map(Path, sys.argv[1:])


def read(d, k):
    return pd.read_csv(
        d / "tables" / (k + ".csv"),
        dtype={"scan": str},
        float_precision="round_trip",
        low_memory=False,
    )


for name in [
    "local_checks",
    "local_trials",
    "reference_quality",
    "matched_sensitivity",
    "global_checks",
]:
    a, b = read(old, name), read(new, name)
    v = b[b.method != "ndt"].copy() if "method" in b else b.copy()
    if "common_four" in v:
        v["common"] = v.common_four.astype(bool)
    pd.testing.assert_frame_equal(
        a, v[a.columns].reset_index(drop=True), check_exact=True, check_dtype=False
    )
c = read(new, "local_checks")
keys = ["stage", "scan", "method", "trial"]
assert len(c) == 25360 and not c.duplicated(keys).any()
p = c[c.stage == "primary"]
assert len(p) == 10780 and p.groupby(["scan", "trial"]).method.nunique().eq(5).all()
assert p.common.eq(p.groupby("scan").eligible.transform("all")).all()
orig = p[p.common_four == True]
paired = p[p.common]
assert set(orig.scan) - set(paired.scan) == {"02634"}
assert orig.groupby("method").plane.sum().to_dict() == dict(
    icp=523, plane_icp=700, gicp=692, vgicp=247
)
assert paired.groupby("method").size().eq(1276).all()
assert paired.groupby("method").plane.sum().to_dict() == dict(
    icp=493, plane_icp=663, gicp=654, vgicp=233, ndt=330
)
assert len(read(new, "report_paired")) == 10
s = read(new, "ndt_sensitivity")
assert len(s) == 7 and (s.variant - s.primary == s.gains - s.losses).all()
assert set(s.stage) == {
    "resolution2",
    "resolution4",
    "step1",
    "epsilon1e-4",
    "cap10k",
    "prior10",
    "voxel1",
}
print(
    "PASS historical rows, primary starts, both masks, ten contrasts and seven sensitivity settings"
)
