from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meyer_et_al.cli import main
from meyer_et_al.manifest_builder import write_manifest
from meyer_et_al.visualization.plots import bin_trace, psth_by_session

REPO_PROTOCOL = Path(__file__).resolve().parents[1] / "protocols" / "ebcc.yaml"
BIN_WIDTH = 2000 / 3968
N_BINS = 3968


def test_bins_are_aligned_to_cs_onset():
    time_ms = np.arange(1, N_BINS + 1) * BIN_WIDTH
    trace = (time_ms >= 500).astype(float)  # steps up exactly at CS onset
    centers, values = bin_trace(trace, time_ms, 500, 10)
    assert centers[0] == -485 and centers[-1] == 1495
    np.testing.assert_allclose(np.diff(centers), 10)
    # a bin never straddles CS onset: all bins before 0 are 0, all after are 1
    assert set(values[centers < 0]) == {0.0}
    assert set(values[centers > 0]) == {1.0}


def test_sem_is_across_animals():
    traces = pd.DataFrame({
        "animal_id": ["A", "B", "C", "A"],
        "session_number": [1, 1, 1, 2],
        "time_ms": [5.0, 5.0, 5.0, 5.0],
        "emg": [1.0, 2.0, 3.0, 4.0],
    })
    psth = psth_by_session(traces).set_index("session_number")
    assert psth.loc[1, "mean"] == 2.0
    assert psth.loc[1, "sem"] == pytest.approx(1.0 / np.sqrt(3))
    assert psth.loc[1, "n_animals"] == 3
    assert np.isnan(psth.loc[2, "sem"])  # one animal: no SEM


def test_zscore_uses_pooled_session_baseline(tmp_path, ebcc_csv):
    from meyer_et_al.manifest import load_manifest
    from meyer_et_al.preprocessing.cleaning import baseline_window
    from meyer_et_al.preprocessing.preprocess import preprocess_manifest
    from meyer_et_al.protocol import load_protocol
    from meyer_et_al.visualization.plots import animal_traces

    rng = np.random.default_rng(5)
    data = 0.1 + rng.normal(0, 0.01, size=(6, N_BINS))
    ebcc_csv(tmp_path / "data" / "R301_Session1.csv", data)
    (tmp_path / "protocols").mkdir()
    (tmp_path / "protocols" / "ebcc.yaml").write_text(REPO_PROTOCOL.read_text())
    write_manifest(tmp_path / "manifest.yaml", tmp_path / "data")
    manifest = load_manifest(tmp_path / "manifest.yaml")
    preprocess_manifest(manifest, tmp_path / "prep")
    protocol = load_protocol(REPO_PROTOCOL)

    traces = animal_traces(manifest, manifest.experiments[0], protocol,
                           tmp_path / "prep", 10.0, False, zscore=True)
    saved = np.load(tmp_path / "prep" / "R301_S01.npz")["data"]
    baseline = saved[:, baseline_window(protocol, BIN_WIDTH)]
    z = (saved.mean(axis=0) - baseline.mean()) / baseline.std(ddof=1)
    time_ms = np.arange(1, N_BINS + 1) * BIN_WIDTH
    _, expected = bin_trace(z, time_ms, 500, 10)
    np.testing.assert_allclose(traces["emg"].to_numpy(), expected)
    # baseline bins sit near 0 in z units
    assert abs(traces.loc[traces["time_ms"].between(-290, -10), "emg"].mean()) < 0.5

    with pytest.raises(ValueError, match="either"):
        animal_traces(manifest, manifest.experiments[0], protocol,
                      tmp_path / "prep", 10.0, True, zscore=True)


def test_cli_psth_writes_figure_and_data(tmp_path, ebcc_csv):
    rng = np.random.default_rng(3)
    for animal in ("R301", "R302"):
        for session in (1, 2):
            ebcc_csv(tmp_path / "data" / f"{animal}_Session{session}.csv",
                     rng.random((4, N_BINS)) * 0.2)
    (tmp_path / "protocols").mkdir()
    (tmp_path / "protocols" / "ebcc.yaml").write_text(REPO_PROTOCOL.read_text())
    write_manifest(tmp_path / "manifest.yaml", tmp_path / "data")
    manifest, prep, out = (str(tmp_path / p) for p in ("manifest.yaml", "prep", "fig"))

    assert main(["preprocess", manifest, "-o", prep]) == 0
    assert main(["psth", manifest, "-i", prep, "-o", out, "--bin-ms", "20",
                 "--baseline-subtract", "--ymax", "1"]) == 0
    assert main(["psth", manifest, "-i", prep, "-o", str(tmp_path / "z"), "--zscore"]) == 0
    with pytest.raises(SystemExit):  # the two options can't be combined
        main(["psth", manifest, "-i", prep, "--zscore", "--baseline-subtract"])

    assert (tmp_path / "fig" / "psth_ebcc.png").stat().st_size > 10_000
    assert (tmp_path / "fig" / "psth_ebcc.svg").is_file()
    psth = pd.read_csv(tmp_path / "fig" / "psth_ebcc.csv")
    assert sorted(psth["session_number"].unique()) == [1, 2]
    assert (psth["n_animals"] == 2).all()
    assert np.allclose(np.diff(psth[psth["session_number"] == 1]["time_ms"]), 20)
    animals = pd.read_csv(tmp_path / "fig" / "psth_ebcc_animals.csv")
    assert set(animals["animal_id"]) == {"R301", "R302"}


def test_cli_psth_individual_sessions(tmp_path, ebcc_csv):
    rng = np.random.default_rng(4)
    for animal in ("R301", "R302"):
        for session in (1, 2, 3):
            ebcc_csv(tmp_path / "data" / f"{animal}_Session{session}.csv",
                     rng.random((4, N_BINS)) * 0.2)
    (tmp_path / "protocols").mkdir()
    (tmp_path / "protocols" / "ebcc.yaml").write_text(REPO_PROTOCOL.read_text())
    write_manifest(tmp_path / "manifest.yaml", tmp_path / "data")
    manifest, prep, out = (str(tmp_path / p) for p in ("manifest.yaml", "prep", "fig"))

    assert main(["preprocess", manifest, "-o", prep]) == 0
    assert main(["psth", manifest, "-i", prep, "-o", out, "--sessions", "1", "3",
                 "--individual"]) == 0
    fig = tmp_path / "fig"
    for name in ("psth_ebcc_session01", "psth_ebcc_session03"):
        assert (fig / f"{name}.png").stat().st_size > 10_000
        assert (fig / f"{name}.svg").is_file()
    assert not (fig / "psth_ebcc_session02.png").exists()
    psth = pd.read_csv(fig / "psth_ebcc.csv")
    assert sorted(psth["session_number"].unique()) == [1, 3]
    # asking for a session that isn't in the manifest is an error, not an empty plot
    assert main(["psth", manifest, "-i", prep, "-o", out, "--sessions", "9"]) == 1


def test_cli_trials_writes_one_waterfall_per_session(tmp_path, ebcc_csv):
    from meyer_et_al.manifest import load_manifest
    from meyer_et_al.preprocessing.cleaning import baseline_window
    from meyer_et_al.protocol import load_protocol
    from meyer_et_al.visualization.waterfall import trial_matrix

    rng = np.random.default_rng(6)
    for animal in ("R301", "R302"):
        for session in (1, 2):
            data = 0.1 + rng.normal(0, 0.01, size=(5, N_BINS))
            data[0, 500:600] = 0.9  # trial 1 fails screening (pre-CS blink)
            ebcc_csv(tmp_path / "data" / f"{animal}_Session{session}.csv", data)
    (tmp_path / "protocols").mkdir()
    (tmp_path / "protocols" / "ebcc.yaml").write_text(REPO_PROTOCOL.read_text())
    write_manifest(tmp_path / "manifest.yaml", tmp_path / "data")
    manifest, prep, out = (str(tmp_path / p) for p in ("manifest.yaml", "prep", "trials"))

    assert main(["preprocess", manifest, "-o", prep]) == 0
    assert main(["trials", manifest, "-i", prep, "-o", out, "--sessions", "2",
                 "--animals", "R302", "--zmax", "10", "--elev", "20",
                 "--azim", "-45"]) == 0
    assert [p.name for p in sorted((tmp_path / "trials").iterdir())] == [
        "trials_R302_S02.png", "trials_R302_S02.svg"]
    assert main(["trials", manifest, "-i", prep, "-o", out, "--sessions", "7"]) == 1

    # every trial is kept, z-scored against the included trials' baseline only
    protocol = load_protocol(REPO_PROTOCOL)
    centers, values, trials = trial_matrix(tmp_path / "prep" / "R301_S01.npz",
                                           protocol, 10.0)
    assert values.shape == (5, centers.size)
    assert list(trials["included"]) == [False, True, True, True, True]
    saved = np.load(tmp_path / "prep" / "R301_S01.npz")["data"]
    baseline = saved[1:, baseline_window(protocol, BIN_WIDTH)]
    z = (saved[2] - baseline.mean()) / baseline.std(ddof=1)
    _, expected = bin_trace(z, np.arange(1, N_BINS + 1) * BIN_WIDTH, 500, 10)
    np.testing.assert_allclose(values[2], expected)
    assert load_manifest(tmp_path / "manifest.yaml")  # manifest untouched
