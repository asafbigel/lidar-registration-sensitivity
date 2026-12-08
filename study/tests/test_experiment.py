from copy import deepcopy
from pathlib import Path

import numpy as np

from lidar_study.experiment import run
from lidar_study.registration import Result
from lidar_study.report import report, result_table, summarize


def test_global_count_reference_exclusion_and_resume(dataset_config, monkeypatch):
    config = dataset_config
    config.arms = ["icp", "fpfh"]
    config.reference.min_inliers = 1
    calls = []

    def fake_coarse(source, target, config, seed):
        calls.append(seed)
        return Result(np.eye(4), 0.1, None, 30)

    monkeypatch.setattr("lidar_study.experiment.fpfh_registration", fake_coarse)
    records = run(config)
    assert len(calls) == 2
    global_records = [row for row in records if row["kind"] == "global"]
    local_records = [row for row in records if row["kind"] == "local"]
    assert len(global_records) == 2
    assert len(local_records) == 8
    assert all(row["pair_sha256"] for row in global_records + local_records)
    resumed = run(config)
    assert len(calls) == 2
    assert len(resumed) == len(records)
    assert report(Path(config.output)).exists()
    references = {(r["location"], r["method"]): r for r in records if r["kind"] == "reference"}
    for row in global_records + local_records:
        if row["status"] == "ok":
            ref = references[(row["location"], row["reference_method"])]
            assert row["reference_overlap"] == ref["fit"]["overlap_1m"]
            np.testing.assert_allclose(row["reference_transform"], ref["transform"])
            assert row["registration_s"] >= row["refinement_s"]
    ablation_config = deepcopy(config)
    ablation_config.output = str(Path(config.output).parent / "ablation")
    ablation_config.local.max_correspondence_distance_m = 6.0
    ablation = run(
        ablation_config, prepared_root=Path(config.output), coarse_root=Path(config.output)
    )
    assert len(calls) == 2  # No new FPFH or neural predictions for a gate ablation.
    assert len(ablation) == len(records)
    for row in ablation:
        if row["kind"] == "global":
            assert row["coarse_reused_from"]
            primary = next(r for r in global_records if r["location"] == row["location"])
            np.testing.assert_array_equal(
                row["coarse_result"]["transform"], primary["coarse_result"]["transform"]
            )


def test_location_weighting_not_pseudoreplicated():
    rows = []
    for location, count, success, reliable in [
        ("a", 10, True, True),
        ("b", 1, False, True),
        ("c", 20, True, False),
    ]:
        for index in range(count):
            rows.append(
                {
                    "location": location,
                    "kind": "local",
                    "method": "icp",
                    "trial_id": str(index),
                    "status": "ok",
                    "reference_reliable": reliable,
                    "reference_overlap": 0.5,
                    "success_1m_5deg": success,
                    "success_2m_10deg": success,
                    "total_s": 1,
                }
            )
    locations, summary = summarize(result_table(rows))
    assert summary.iloc[0].location_mean_success == 0.5
    assert summary.iloc[0].eligible_locations == 2
    assert summary.iloc[0].eligible_attempts == 11
    assert locations.loc[locations.location == "c", "success_rate"].isna().all()
