"""Synthetic reference values exported from the previous PCL 1.14.0 runner."""

import json, os
from pathlib import Path
import numpy as np, pytest
from lidar_study.config import LocalConfig
from lidar_study.registration import LocalRegistration, LOCAL_TYPES, ALL_LOCAL_TYPES
from lidar_study.ndt import PCLNDT

here = Path(__file__).resolve().parent
native = Path(
    os.environ.get("LIDAR_NDT_LIBRARY", here.parent / "native/ndt/build/libregistration_ndt.so")
)
built = pytest.mark.skipif(not native.is_file(), reason="optional PCL bridge is not built")


def clouds():
    t = np.random.default_rng(321).normal(size=(3200, 3)) * [5, 4, 1]
    return t - [0.5, -0.1, 0.2], t


@built
@pytest.mark.parametrize(
    "res,x,T,it,status,score", json.loads((here / "ndt_expected.json").read_text())
)
def test_station_parity(res, x, T, it, status, score):
    a = LocalRegistration(*clouds(), LocalConfig(threads=1, ndt_resolution_m=res), 0.5)
    g = np.eye(4)
    g[0, 3] = x
    b = a.align("ndt", g)
    np.testing.assert_allclose(b.transform, T, rtol=0, atol=1e-7)
    assert b.iterations == it and b.details["status"] == status
    assert b.converged == (status == "converged")
    assert b.details["score"] == pytest.approx(score, abs=1e-7, rel=0)
    assert b.runtime_s > 0 and b.preprocessing_s > 0


@built
def test_reuse_and_gate_independence():
    s, t = clouds()
    g = np.eye(4)
    a = PCLNDT(s, t, LocalConfig(max_correspondence_distance_m=0.01))
    b = a.align(g)
    a.align(np.diag([1.0, -1.0, -1.0, 1.0]))
    for other in [a.align(g), PCLNDT(s, t, LocalConfig(max_correspondence_distance_m=90)).align(g)]:
        np.testing.assert_allclose(other.transform, b.transform, atol=1e-9)
    with pytest.raises(ValueError):
        a.align(np.zeros((4, 4)))


@pytest.mark.parametrize(
    "kw", [dict(ndt_resolution_m=0), dict(ndt_step_size=-1), dict(ndt_epsilon=np.nan)]
)
def test_invalid(kw):
    with pytest.raises(ValueError):
        PCLNDT(*clouds(), LocalConfig(**kw))


def test_opt_in_and_legacy_constructor():
    assert list(LOCAL_TYPES) == ["icp", "plane_icp", "gicp", "vgicp"]
    assert set(ALL_LOCAL_TYPES) == set(LOCAL_TYPES) | {"ndt"}
    c = LocalConfig(42, 2.0, 17, 1)
    assert (c.max_iterations, c.threads, c.ndt_resolution_m, c.ndt_step_size, c.ndt_epsilon) == (
        42,
        1,
        3,
        10,
        1e-6,
    )
