from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meyer_et_al.cli import main
from meyer_et_al.manifest import load_manifest
from meyer_et_al.manifest_builder import write_manifest
from meyer_et_al.preprocessing.cleaning import baseline_window, ms_to_bin
from meyer_et_al.preprocessing.preprocess import preprocess_manifest
from meyer_et_al.protocol import ProtocolError, load_protocol, protocol_from_dict

REPO_PROTOCOL = Path(__file__).resolve().parents[1] / "protocols" / "ebcc.yaml"
BIN_WIDTH = 2000 / 3968


def test_ms_to_bin_matches_matlab_round():
    # MATLAB: round(200/binwidth)=397, round(500/binwidth)=992, round(975/binwidth)=1934
    assert ms_to_bin(200, BIN_WIDTH) == 397
    assert ms_to_bin(500, BIN_WIDTH) == 992
    assert ms_to_bin(975, BIN_WIDTH) == 1934
    # Halves round away from zero, like MATLAB (Python's round(2.5) is 2).
    assert ms_to_bin(2.5, 1.0) == 3


def test_baseline_window_is_matlab_range():
    protocol = load_protocol(REPO_PROTOCOL)
    # MATLAB Trial1Start_bin:(CS1onset_bin-1) = 397:991 (1-based, inclusive)
    assert baseline_window(protocol, BIN_WIDTH) == slice(396, 991)


def test_protocol_timing_must_be_in_order():
    raw = {
        "timing": {
            "baseline_start_ms": 200, "cs_onset_ms": 500, "startle_end_ms": 580,
            "early_end_ms": 580, "us_onset_ms": 400, "us_offset_ms": 1040,
        },
        "thresholds": {
            "cr_above_baseline": 0.5, "bad_trial": 0.5, "pre_cs_blink": 0.5, "double_cr": 1.0,
        },
    }
    with pytest.raises(ProtocolError, match="in order"):
        protocol_from_dict(raw)


@pytest.fixture
def project(tmp_path, ebcc_csv, n_bins):
    """Two sessions; session 1 is split into two files."""
    window = baseline_window(load_protocol(REPO_PROTOCOL), BIN_WIDTH)
    quiet = np.full((3, n_bins), 0.1)
    blink = quiet.copy()
    blink[1, window.start + 10] = 0.8  # trial 2 has a pre-CS blink
    ebcc_csv(tmp_path / "data" / "R301_Session1.csv", blink)
    ebcc_csv(tmp_path / "data" / "R301_Session1B.csv", quiet[:2])
    ebcc_csv(tmp_path / "data" / "R301_Session2.csv", quiet)
    (tmp_path / "protocols").mkdir()
    (tmp_path / "protocols" / "ebcc.yaml").write_text(REPO_PROTOCOL.read_text())
    write_manifest(tmp_path / "manifest.yaml", tmp_path / "data")
    return tmp_path


def test_preprocess_joins_parts_and_flags_trials(project):
    summary = preprocess_manifest(load_manifest(project / "manifest.yaml"), project / "out")

    assert summary["n_trials"].tolist() == [5, 3]
    assert summary["n_bad"].tolist() == [1, 0]

    trials = pd.read_csv(project / "out" / "R301_S01_trials.csv")
    assert trials["trial"].tolist() == [1, 2, 3, 4, 5]
    assert trials["part"].tolist() == ["A", "A", "A", "B", "B"]
    assert trials["file_trial"].tolist() == [1, 2, 3, 1, 2]
    assert trials["bad_trial"].tolist() == [False, True, False, False, False]
    assert trials["cr_threshold"].iloc[0] == pytest.approx(0.6)

    saved = np.load(project / "out" / "R301_S01.npz")
    assert saved["data"].shape == (5, 3968)
    assert saved["included"].tolist() == [True, False, True, True, True]
    assert (project / "out" / "preprocessing_summary.csv").is_file()


def test_trials_after_max_trials_are_excluded(project):
    protocol_file = project / "protocols" / "ebcc.yaml"
    protocol_file.write_text(
        protocol_file.read_text().replace("max_trials: 100", "max_trials: 4")
    )
    summary = preprocess_manifest(load_manifest(project / "manifest.yaml"), project / "out")
    assert summary["n_over_trial_limit"].tolist() == [1, 0]

    trials = pd.read_csv(project / "out" / "R301_S01_trials.csv")
    assert trials["over_trial_limit"].tolist() == [False, False, False, False, True]
    assert trials["included"].tolist() == [True, False, True, True, False]


def test_repo_protocol_limits_sessions_to_100_trials():
    assert load_protocol(REPO_PROTOCOL).max_trials == 100


def test_bad_max_trials_rejected():
    raw = {
        "timing": {
            "baseline_start_ms": 200, "cs_onset_ms": 500, "startle_end_ms": 580,
            "early_end_ms": 580, "us_onset_ms": 975, "us_offset_ms": 1040,
        },
        "thresholds": {
            "cr_above_baseline": 0.5, "bad_trial": 0.5, "pre_cs_blink": 0.5, "double_cr": 1.0,
        },
        "session": {"max_trials": 0},
    }
    with pytest.raises(ProtocolError, match="max_trials"):
        protocol_from_dict(raw)


def test_cli_preprocess(project, capsys):
    out = project / "cli_out"
    assert main(["preprocess", str(project / "manifest.yaml"), "-o", str(out)]) == 0
    assert "2 session(s), 8 trial(s); 1 bad trial(s) and 0 trial(s) past" in capsys.readouterr().out


def test_cli_preprocess_reports_missing_files(project, capsys):
    (project / "data" / "R301_Session2.csv").unlink()
    assert main(["preprocess", str(project / "manifest.yaml")]) == 1
    assert "R301_Session2.csv" in capsys.readouterr().err
