import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from matlab_reference import score_cs1_us
from meyer_et_al.analysis.ebcc import onset_histogram, score_trials, summarize_session
from meyer_et_al.cli import main
from meyer_et_al.manifest_builder import write_manifest
from meyer_et_al.preprocessing.cleaning import ms_to_bin, screen_trials
from meyer_et_al.protocol import load_protocol

REPO_PROTOCOL = Path(__file__).resolve().parents[1] / "protocols" / "ebcc.yaml"
BIN_WIDTH = 2000 / 3968
N_BINS = 3968


@pytest.fixture
def protocol():
    return load_protocol(REPO_PROTOCOL)


def trial_table(data, protocol, max_trials=None):
    table = screen_trials(data, protocol, BIN_WIDTH)
    table.insert(0, "trial", np.arange(1, len(data) + 1))
    if max_trials is not None:
        over = table["trial"] > max_trials
        table["over_trial_limit"] = over
        table["included"] = table["included"] & ~over
    return table


def bin_index(ms):
    """Python index of the bin MATLAB calls round(ms / binwidth)."""
    return ms_to_bin(ms, BIN_WIDTH) - 1


def test_cr_trial_is_scored_like_the_script(protocol):
    data = np.full((1, N_BINS), 0.1)
    onset_j = bin_index(800)  # CR starts 300 ms after CS onset
    data[0, onset_j : onset_j + 20] = 0.9
    data[0, onset_j + 5] = 1.5  # peak
    data[0, bin_index(1060)] = 2.0  # UR

    scores = score_trials(data, trial_table(data, protocol), protocol, BIN_WIDTH)
    row = scores.iloc[0]
    assert row["cr"] and row["category"] == 1
    assert row["cr_onset_ms"] == pytest.approx((onset_j + 1) * BIN_WIDTH - 500)
    first_cr_bin = ms_to_bin(580, BIN_WIDTH) + 1
    assert row["cr_peak_ms"] == pytest.approx((onset_j + 5 - (first_cr_bin - 1)) * BIN_WIDTH + 80)
    assert row["cr_amp"] == 1.5
    assert row["ur_amp"] == 2.0
    assert not row["startle"]


def test_no_cr_and_startle(protocol):
    data = np.full((2, N_BINS), 0.1)
    data[1, bin_index(540)] = 1.0  # startle only
    scores = score_trials(data, trial_table(data, protocol), protocol, BIN_WIDTH)
    assert scores["cr"].tolist() == [False, False]
    assert scores["category"].tolist() == [0, 0]
    assert scores["startle"].tolist() == [False, True]
    assert scores["cr_mag"].tolist() == [0.0, 0.0]
    assert scores["cr_onset_ms"].isna().all()


def test_rejected_trials_are_not_scored(protocol):
    data = np.full((1, N_BINS), 0.1)
    data[0, bin_index(300)] = 0.8  # pre-CS blink
    data[0, bin_index(800)] = 1.0
    scores = score_trials(data, trial_table(data, protocol), protocol, BIN_WIDTH)
    row = scores.iloc[0]
    assert row["category"] == -1 and not row["cr"] and math.isnan(row["ur_amp"])


def test_matches_literal_matlab_port_on_random_trials(protocol):
    rng = np.random.default_rng(7)
    data = rng.gamma(2.0, 0.03, size=(110, N_BINS))
    # add CR-like bumps of varying onset and size to half the trials
    for i in range(0, 110, 2):
        start = bin_index(rng.uniform(600, 950))
        data[i, start : start + 60] += rng.uniform(0.3, 1.5)
    data[5, bin_index(250)] += 1.0  # a pre-CS blink

    table = trial_table(data, protocol, max_trials=100)
    scores = score_trials(data, table, protocol, BIN_WIDTH)
    summary = summarize_session(scores, protocol)
    ref_trials, ref = score_cs1_us(data.tolist(), len(data), BIN_WIDTH, list(range(1, 101)))

    scored = scores[scores["included"]].set_index("trial")
    assert sorted(scored.index) == sorted(ref_trials)
    for trial, expected in ref_trials.items():
        got = scored.loc[trial]
        for key in ["category", "cr", "startle", "early_cr", "ur_amp", "cr_mag"]:
            assert got[key] == pytest.approx(expected[key]), (trial, key)
        if expected["cr"]:
            for key in ["cr_onset_ms", "cr_peak_ms", "cr_amp"]:
                assert got[key] == pytest.approx(expected[key]), (trial, key)

    for key in ["pct_cr", "pct_startle", "pct_early_cr", "pct_pre_cs_blink", "cr_mag",
                "cr_amp", "cr_onset_ms", "cr_onset_sd_ms", "cr_peak_ms", "cr_peak_sd_ms",
                "ur_amp", "n_scored", "n_cr"]:
        assert summary[key] == pytest.approx(ref[key]), key
    assert [summary[f"cr_onset_bin_{k}"] for k in range(1, 16)] == ref["bins"]
    assert summary["n_trials"] == 100


def test_pre_cs_blink_percent_uses_trials_in_session(protocol):
    data = np.full((20, N_BINS), 0.1)
    data[[0, 1], bin_index(300)] = 0.8  # 2 of 20 trials
    scores = score_trials(data, trial_table(data, protocol), protocol, BIN_WIDTH)
    assert summarize_session(scores, protocol)["pct_pre_cs_blink"] == pytest.approx(10.0)


def test_session_without_crs_gives_nan_not_zero(protocol):
    data = np.full((5, N_BINS), 0.1)
    summary = summarize_session(
        score_trials(data, trial_table(data, protocol), protocol, BIN_WIDTH), protocol
    )
    assert summary["pct_cr"] == 0.0
    assert math.isnan(summary["cr_amp"]) and math.isnan(summary["cr_onset_ms"])
    assert summary["cr_mag"] == 0.0


def test_onset_histogram_bins(protocol):
    size = (975 - 500) / 15
    counts = onset_histogram(np.array([1.0, size, size + 0.01, 474.0]), protocol)
    assert counts[0] == 2 and counts[1] == 1 and counts[14] == 1 and counts.sum() == 4


def test_cli_score(tmp_path, ebcc_csv, protocol):
    data = np.full((3, N_BINS), 0.1)
    data[0, bin_index(800) : bin_index(800) + 10] = 1.0
    ebcc_csv(tmp_path / "data" / "R301_Session1.csv", data)
    (tmp_path / "protocols").mkdir()
    (tmp_path / "protocols" / "ebcc.yaml").write_text(REPO_PROTOCOL.read_text())
    write_manifest(tmp_path / "manifest.yaml", tmp_path / "data", groups={"R301": "control"})

    manifest = str(tmp_path / "manifest.yaml")
    prep, out = str(tmp_path / "prep"), str(tmp_path / "scores")
    assert main(["score", manifest, "-i", prep, "-o", out]) == 1  # not preprocessed yet
    assert main(["preprocess", manifest, "-o", prep]) == 0
    assert main(["score", manifest, "-i", prep, "-o", out]) == 0

    sessions = pd.read_csv(tmp_path / "scores" / "session_scores.csv")
    assert sessions.loc[0, "group"] == "control"
    assert sessions.loc[0, "n_cr"] == 1 and sessions.loc[0, "pct_cr"] == pytest.approx(100 / 3)
    trials = pd.read_csv(tmp_path / "scores" / "R301_S01_trial_scores.csv")
    assert trials["category"].tolist() == [1, 0, 0]
