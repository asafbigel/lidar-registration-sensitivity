from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lidar_study.config import load_config
from lidar_study.data import inspect_dataset, prepare, read_pcd_header, route_candidates


def test_sensor_ids_and_viewpoint_origins(dataset_config):
    trajectory, metadata = inspect_dataset(dataset_config)
    assert metadata["matched_scan_ids"] == 6
    np.testing.assert_allclose(trajectory.x, [0, 5, 10, 15, 20, 25])
    np.testing.assert_allclose(trajectory.y, 0)
    assert metadata["additional_z_adjustment_applied_m"] == 0
    broken = Path(dataset_config.dataset) / "LIDAR_SCANS/laserscanner2/00011.pcd"
    broken.unlink()
    with pytest.raises(ValueError, match="IDs do not match"):
        inspect_dataset(replace(dataset_config, output=dataset_config.output + "_new"))


def test_fixed_crop_error_changes_only_target_not_source(dataset_config):
    first = prepare(dataset_config)
    shifted_config = replace(
        dataset_config, output=dataset_config.output + "_shifted", prior_error_m=10
    )
    shifted = prepare(shifted_config)
    for a, b in zip(first, shifted, strict=True):
        assert a["scan_ids"] == b["scan_ids"]
        assert a["origin"] == b["origin"]
        with (
            np.load(Path(dataset_config.output) / a["file"]) as original,
            np.load(Path(shifted_config.output) / b["file"]) as other,
        ):
            np.testing.assert_array_equal(original["source"], other["source"])
            assert not np.array_equal(original["target"], other["target"])
        assert np.linalg.norm(np.array(b["crop_center"]) - b["origin"]) == pytest.approx(10)
    assert first == prepare(dataset_config)
    with pytest.raises(ValueError, match="Configuration changed"):
        prepare(replace(dataset_config, voxel_size_m=1.0))


def test_route_windows_do_not_bridge_discontinuity():
    trajectory = pd.DataFrame({"x": [0, 5, 10, 100, 105, 110], "y": [0] * 6, "z": [0] * 6})
    candidates = route_candidates(trajectory, 10, 20)
    assert [(c["start"], c["end"]) for c in candidates] == [(0, 2), (3, 5)]
    assert all(c["length_m"] == 10 for c in candidates)


def test_malformed_header_and_cyclic_config_are_errors(tmp_path):
    header = tmp_path / "bad.pcd"
    header.write_text("DATA binary\n")
    with pytest.raises(ValueError, match="Missing"):
        read_pcd_header(header)
    config = tmp_path / "cyclic.yaml"
    config.write_text("extends: cyclic.yaml\n")
    with pytest.raises(ValueError, match="Cyclic"):
        load_config(config)
    config.write_text("voxel_size_m: -1\n")
    with pytest.raises(ValueError, match="positive"):
        load_config(config)
