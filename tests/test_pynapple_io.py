import warnings
from pathlib import Path

import numpy as np
import pynapple as nap
import pytest

from meyer_et_al.io.pynapple_io import load_preprocessed, to_pynapple
from meyer_et_al.manifest import load_manifest
from meyer_et_al.manifest_builder import write_manifest
from meyer_et_al.preprocessing.cleaning import scoring_windows
from meyer_et_al.preprocessing.preprocess import iter_preprocessed, preprocess_manifest
from meyer_et_al.protocol import load_protocol

REPO_PROTOCOL = Path(__file__).resolve().parents[1] / "protocols" / "ebcc.yaml"
BIN_WIDTH = 2000 / 3968


@pytest.fixture
def project(tmp_path, ebcc_csv, n_bins):
    rng = np.random.default_rng(1)
    ebcc_csv(tmp_path / "data" / "R301_Session1.csv", rng.random((3, n_bins)) * 0.3)
    ebcc_csv(tmp_path / "data" / "R301_Session1B.csv", rng.random((2, n_bins)) * 0.3)
    (tmp_path / "protocols").mkdir()
    (tmp_path / "protocols" / "ebcc.yaml").write_text(REPO_PROTOCOL.read_text())
    write_manifest(tmp_path / "manifest.yaml", tmp_path / "data")
    return tmp_path


def test_scoring_windows_match_matlab_bins():
    windows = scoring_windows(load_protocol(REPO_PROTOCOL), BIN_WIDTH)
    # early (CS1alpha+1 .. CS1early) is empty because both are 580 ms.
    assert windows == {
        "baseline": (397, 991),
        "startle": (992, 1151),
        "cr": (1152, 1933),
        "ur": (2063, 2261),
    }


def test_to_pynapple_shapes_and_metadata(project):
    protocol = load_protocol(REPO_PROTOCOL)
    result = next(iter_preprocessed(load_manifest(project / "manifest.yaml")))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no Pynapple warnings
        session = to_pynapple(result, protocol)

    assert isinstance(session.emg, nap.TsdFrame)
    assert session.emg.shape == (3968, 5)
    assert session.emg.columns.tolist() == [1, 2, 3, 4, 5]
    assert session.emg.part.tolist() == ["A", "A", "A", "B", "B"]
    assert session.emg.t[0] == pytest.approx(BIN_WIDTH / 1000)
    assert session.events["us_onset"].t.tolist() == [0.975]
    assert session.session_id == "R301_S01"


def test_restrict_keeps_exactly_the_matlab_bins(project):
    protocol = load_protocol(REPO_PROTOCOL)
    result = next(iter_preprocessed(load_manifest(project / "manifest.yaml")))
    session = to_pynapple(result, protocol)
    for name, (first, last) in scoring_windows(protocol, BIN_WIDTH).items():
        restricted = session.emg.restrict(session.epoch(name)).values.T
        np.testing.assert_array_equal(restricted, result.data[:, first - 1 : last])

    baseline = session.emg.restrict(session.epoch("baseline")).values.mean(axis=0)
    np.testing.assert_allclose(baseline, session.emg.baseline_mean.to_numpy())


def test_load_preprocessed_matches_fresh_conversion(project):
    protocol = load_protocol(REPO_PROTOCOL)
    manifest = load_manifest(project / "manifest.yaml")
    preprocess_manifest(manifest, project / "out")
    fresh = to_pynapple(next(iter_preprocessed(manifest)), protocol)
    loaded = load_preprocessed(project / "out" / "R301_S01.npz", protocol)

    np.testing.assert_array_equal(loaded.emg.values, fresh.emg.values)
    assert loaded.emg.included.tolist() == fresh.emg.included.tolist()
    assert loaded.emg.part.tolist() == ["A", "A", "A", "B", "B"]
    assert (loaded.animal_id, loaded.session_number) == ("R301", 1)
    included = loaded.emg[:, loaded.emg.included]
    assert included.shape[1] == int(loaded.emg.included.sum())
