from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from lidar_study.approved_data import prepare_paired_scans, select_spatial_indices, shared_sample
from lidar_study.approved_study import attempt_registration
from lidar_study.experiment import run
from lidar_study.registration import RegistrationFailure
from lidar_study.storage import file_hash, write_json


def test_selection_deterministic_and_excluded_ids():
    xy = np.array([[0, 0], [10, 0], [20, 0], [30, 0], [40, 0]])
    allowed = np.array([True, False, True, True, True])
    result = select_spatial_indices(xy, 3, allowed)
    np.testing.assert_array_equal(result, select_spatial_indices(xy, 3, allowed))
    assert 1 not in result and len(set(result)) == 3


def test_shared_cap_preserves_exact_arrays_and_prefix_seed():
    points = np.arange(300).reshape(100, 3)
    source, indices = shared_sample(points, 20, 42, "00123", 100)
    np.testing.assert_array_equal(source, points[indices])
    np.testing.assert_array_equal(source, shared_sample(points, 20, 42, "00123", 100)[0])
    assert len(source) == 20


def test_paired_sources_fixed_origin_and_crop_sensitivity(dataset_config, tmp_path):
    config = deepcopy(dataset_config)
    config.source_unit = "paired_scan"
    config.locations = 1
    config.submap_length_m = 0
    config.shared_point_limit = 100
    config.selection_manifest = str(tmp_path / "selection.json")
    rng = np.random.default_rng(10)
    sources = {}
    for sensor in ("laserscanner1", "laserscanner2"):
        p = Path(config.dataset) / "LIDAR_SCANS" / sensor / "00011.pcd"
        points = rng.uniform([-10, -10, -2], [10, 10, 2], (250, 3))
        header = (
            "VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
            "WIDTH 250\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS 250\nDATA ascii\n"
        )
        p.write_text(header + "\n".join(" ".join(map(str, row)) for row in points) + "\n")
        sources[str(p)] = file_hash(p)
    write_json(
        Path(config.selection_manifest),
        {
            "state": "frozen",
            "locations": [{"scan_id": "00011", "origin": [0, 0, 0], "source_sha256": sources}],
        },
    )
    config.validate()
    pairs = prepare_paired_scans(config)
    assert pairs[0]["source_raw_points"] == 500
    assert pairs[0]["scan_ids"] == ["00011"]
    assert pairs[0]["source_points"] == pairs[0]["target_points"] == 100
    changed = deepcopy(config)
    changed.output += "_prior"
    changed.prior_error_m = 10
    other = prepare_paired_scans(changed)
    with (
        np.load(Path(config.output) / pairs[0]["file"]) as a,
        np.load(Path(changed.output) / other[0]["file"]) as b,
    ):
        np.testing.assert_array_equal(a["source"], b["source"])
        np.testing.assert_array_equal(a["origin"], b["origin"])
        assert not np.array_equal(a["target"], b["target"])
    assert prepare_paired_scans(config) == pairs
    with (Path(config.dataset) / "LIDAR_SCANS/laserscanner1/00011.pcd").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="Source data changed"):
        prepare_paired_scans(config)


def test_no_solution_preserved_and_not_rerun_across_gate_or_resume(dataset_config, monkeypatch):
    config = dataset_config
    config.arms = ["plane_icp", "fpfh"]
    calls = []

    def fail(*args):
        calls.append(1)
        raise RegistrationFailure("fewer than three correspondences", "no_solution")

    monkeypatch.setattr("lidar_study.experiment.fpfh_registration", fail)
    rows = run(config)
    globals_ = [r for r in rows if r["kind"] == "global"]
    assert len(calls) == config.locations
    assert all(r["failure_category"] == "no_solution" and "transform" not in r for r in globals_)
    run(config)
    other = deepcopy(config)
    other.output += "_gate"
    other.local.max_correspondence_distance_m = 6
    rows = run(other, prepared_root=Path(config.output), coarse_root=Path(config.output))
    assert len(calls) == config.locations
    assert all(r["coarse_result"] is None for r in rows if r["kind"] == "global")


def test_failed_positive_control_has_no_identity(dataset_config, monkeypatch, tmp_path):
    def fail(*args):
        raise RegistrationFailure("no correspondences", "no_solution")

    monkeypatch.setattr("lidar_study.approved_study.fpfh_registration", fail)
    row = attempt_registration(
        "fpfh", None, None, None, None, dataset_config, 42, tmp_path / "pair.npz", tmp_path
    )
    assert row["status"] == "failed" and row["result"] is None and row["coarse_result"] is None
    assert row["failure_category"] == "no_solution"
