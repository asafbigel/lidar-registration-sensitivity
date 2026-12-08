from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lidar_study.config import Config, LocalConfig
from lidar_study.experiment import reference_flags
from lidar_study.geometry import pose_errors, rigid_transform, transform_points
from lidar_study.registration import LocalRegistration, Result, learned_registration
from lidar_study.storage import write_json


@pytest.mark.integration
@pytest.mark.parametrize("method", ["icp", "plane_icp", "gicp", "vgicp"])
def test_local_recovers_synthetic_noncommuting_pose(method):
    rng = np.random.default_rng(3)
    # Three intersecting non-symmetric surfaces constrain all six degrees of freedom.
    source = rng.uniform(-5, 5, (2400, 3))
    source[:800, 2] = 0
    source[800:1600, 0] = 2
    source[1600:, 1] = -1
    truth = rigid_transform([0.2, -0.1, 0.15], 2)
    target = transform_points(source, truth)
    reg = LocalRegistration(source, target, LocalConfig(threads=1), 0.25)
    result = reg.align(method, rigid_transform([0.4, -0.2, 0.25], 3))
    errors = pose_errors(np.linalg.inv(truth) @ result.transform)
    assert errors["translation_error_m"] < 0.05
    assert errors["rotation_error_deg"] < 0.2
    assert result.inliers > 1000


def test_unreliable_reference_is_explicit():
    result = Result(rigid_transform([3, 0, 0]), 0.1, False, 2, hessian_condition=None)
    flags = reference_flags(result, {"overlap_1m": 0.01}, Config())
    assert {
        "not_converged",
        "too_few_inliers",
        "ill_conditioned",
        "large_georeference_shift",
        "low_overlap",
    } <= set(flags)


def test_worker_preserves_virtualenv_interpreter_path(tmp_path, monkeypatch):
    config = Config()
    repository, weights = tmp_path / "repo", tmp_path / "weights"
    repository.mkdir()
    weights.touch()
    executable = tmp_path / "venv/bin/python"
    executable.parent.mkdir(parents=True)
    executable.symlink_to("/usr/bin/python3")
    config.learned.repository, config.learned.checkpoint = str(repository), str(weights)
    config.learned.python = str(executable)
    work = tmp_path / "work"

    def fake_run(command, **kwargs):
        assert command[0] == str(executable)
        write_json(work / "prediction.json", {"transform": np.eye(4), "correspondences": 10})
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("lidar_study.registration.subprocess.run", fake_run)
    learned_registration(Path("pair.npz"), config, 1, work)
