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
    # panels are lettered in session order; the CSV maps letter to session
    assert psth.groupby("panel")["session_number"].first().to_dict() == {"A": 1, "B": 3}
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
    assert main(["trials", manifest, "-i", prep, "-o", str(tmp_path / "full"),
                 "--sessions", "1", "--animals", "R301", "--no-clip", "--fill"]) == 0
    assert (tmp_path / "full" / "trials_R301_S01.png").is_file()
    with pytest.raises(SystemExit):  # one or the other
        main(["trials", manifest, "-i", prep, "--zmax", "5", "--no-clip"])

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


def _viewer_setup(tmp_path, ebcc_csv):
    from meyer_et_al.protocol import load_protocol
    from meyer_et_al.visualization.viewer import load_session_trials

    data = np.full((6, N_BINS), 0.1)
    time_ms = np.arange(1, N_BINS + 1) * BIN_WIDTH
    data[1, (time_ms > 700) & (time_ms < 900)] = 1.5  # a CR in trial 2
    data[3, (time_ms > 300) & (time_ms < 400)] = 0.9  # pre-CS blink in trial 4
    ebcc_csv(tmp_path / "data" / "R301_Session1.csv", data)
    (tmp_path / "protocols").mkdir()
    (tmp_path / "protocols" / "ebcc.yaml").write_text(REPO_PROTOCOL.read_text())
    write_manifest(tmp_path / "manifest.yaml", tmp_path / "data")
    assert main(["preprocess", str(tmp_path / "manifest.yaml"), "-o",
                 str(tmp_path / "prep")]) == 0
    protocol = load_protocol(REPO_PROTOCOL)
    return load_session_trials(tmp_path / "prep" / "R301_S01.npz", protocol), protocol


def test_viewer_steps_through_filtered_trials(tmp_path, ebcc_csv):
    from types import SimpleNamespace

    import matplotlib.pyplot as plt

    from meyer_et_al.visualization.viewer import TrialViewer, describe, select_trials

    session, protocol = _viewer_setup(tmp_path, ebcc_csv)
    scores = session.scores
    assert list(select_trials(scores, "cr")) == [1]
    assert list(select_trials(scores, "pre-cs-blink")) == [3]
    assert list(select_trials(scores, "excluded")) == [3]
    assert describe(scores.iloc[1]) == "CR"
    assert describe(scores.iloc[3]).startswith("excluded")
    with pytest.raises(ValueError, match="Unknown filter"):
        select_trials(scores, "nope")

    viewer = TrialViewer(session, protocol, start_trial=2)
    assert viewer.position == 1
    assert "trial 2 (2 of 6)" in viewer.fig._suptitle.get_text()
    # the CR onset and peak markers are drawn on a CR trial
    assert any(line.get_label() == "CR onset" for line in viewer.ax.lines)
    for key, expected in (("right", 2), ("up", 5), ("left", 4), ("home", 0), ("end", 5)):
        viewer.on_key(SimpleNamespace(key=key))
        assert viewer.position == expected
    viewer.next_button._observers.process("clicked", None)
    assert viewer.position == 5  # already the last trial: stays put
    viewer.prev_button._observers.process("clicked", None)
    assert viewer.position == 4
    plt.close(viewer.fig)

    included = TrialViewer(session, protocol, which="included")
    assert included.rows.size == 5
    plt.close(included.fig)
    with pytest.raises(ValueError, match="not in"):
        TrialViewer(session, protocol, which="cr", start_trial=3)


def test_cli_view_reports_unknown_session_and_headless(tmp_path, ebcc_csv, capsys):
    _viewer_setup(tmp_path, ebcc_csv)
    manifest, prep = str(tmp_path / "manifest.yaml"), str(tmp_path / "prep")
    assert main(["view", manifest, "R999_S01", "-i", prep]) == 1
    assert "No session 'R999_S01'" in capsys.readouterr().err
    # tests run on the Agg backend, so the window can't open: a clear message, no crash
    assert main(["view", manifest, "R301_S01", "-i", prep]) == 1
    assert "non-interactive" in capsys.readouterr().err


def test_panel_letters():
    from meyer_et_al.visualization.plots import panel_letter

    assert [panel_letter(i) for i in (0, 1, 25, 26, 27)] == ["A", "B", "Z", "AA", "AB"]


def test_psth_figures_have_letters_and_no_title(tmp_path, ebcc_csv):
    import matplotlib.pyplot as plt

    from meyer_et_al.manifest import load_manifest
    from meyer_et_al.visualization import plots

    rng = np.random.default_rng(7)
    for session in (2, 4):
        ebcc_csv(tmp_path / "data" / f"R301_Session{session}.csv",
                 rng.random((4, N_BINS)) * 0.2)
    (tmp_path / "protocols").mkdir()
    (tmp_path / "protocols" / "ebcc.yaml").write_text(REPO_PROTOCOL.read_text())
    write_manifest(tmp_path / "manifest.yaml", tmp_path / "data")
    assert main(["preprocess", str(tmp_path / "manifest.yaml"), "-o",
                 str(tmp_path / "prep")]) == 0

    titles = {}
    real_save = plots._save

    def spy(fig, output):
        titles[output.name] = (
            [ax.get_title(loc="left") for ax in fig.axes if ax.get_visible()],
            fig._suptitle.get_text() if fig._suptitle else "",
        )
        real_save(fig, output)

    plots._save = spy
    try:
        plots.make_psth_figures(load_manifest(tmp_path / "manifest.yaml"),
                                tmp_path / "prep", tmp_path / "fig", individual=True)
    finally:
        plots._save = real_save
        plt.close("all")
    assert titles["psth_ebcc.png"] == (["A", "B"], "")
    assert titles["psth_ebcc_session02.png"] == (["A"], "")
    assert titles["psth_ebcc_session04.png"] == (["B"], "")


def _grouped_project(tmp_path, ebcc_csv, n_trials=(4, 4, 6)):
    rng = np.random.default_rng(8)
    for animal, n in zip(("R301", "R302", "R303"), n_trials):
        for session in (1, 2):
            ebcc_csv(tmp_path / "data" / f"{animal}_Session{session}.csv",
                     0.1 + rng.random((n, N_BINS)) * 0.05)
    (tmp_path / "protocols").mkdir()
    (tmp_path / "protocols" / "ebcc.yaml").write_text(REPO_PROTOCOL.read_text())
    write_manifest(tmp_path / "manifest.yaml", tmp_path / "data",
                   groups={"R301": "control", "R302": "control", "R303": "treated"})
    manifest, prep = str(tmp_path / "manifest.yaml"), str(tmp_path / "prep")
    assert main(["preprocess", manifest, "-o", prep]) == 0
    return manifest, prep


def test_psth_by_group(tmp_path, ebcc_csv):
    from meyer_et_al.visualization import plots

    manifest, prep = _grouped_project(tmp_path, ebcc_csv)
    out = tmp_path / "fig"
    assert main(["psth", manifest, "-i", prep, "-o", str(out), "--zscore",
                 "--by-group", "--individual"]) == 0
    psth = pd.read_csv(out / "psth_ebcc_by_group.csv")
    sizes = psth.groupby("group")["n_animals"].max().to_dict()
    assert sizes == {"control": 2, "treated": 1}
    assert (out / "psth_ebcc_by_group_session01.png").is_file()
    legends = {}
    real_save = plots._save

    def spy(fig, output):
        legends[output.name] = [
            [t.get_text() for t in ax.get_legend().get_texts()] if ax.get_legend() else None
            for ax in fig.axes if ax.get_visible()
        ]
        real_save(fig, output)

    plots._save = spy
    try:  # 2 sessions in 1 row: only the left panel has a legend, names only
        assert main(["psth", manifest, "-i", prep, "-o", str(tmp_path / "legend"),
                     "--by-group"]) == 0
    finally:
        plots._save = real_save
    assert legends["psth_ebcc_by_group.png"] == [["control", "treated"], None]
    animals = pd.read_csv(out / "psth_ebcc_by_group_animals.csv")
    # the group means are the means of that group's animals only
    first = animals[(animals["session_number"] == 1) & (animals["time_ms"] == -485)]
    control = psth[(psth["group"] == "control") & (psth["session_number"] == 1)
                   & (psth["time_ms"] == -485)]
    assert control["mean"].item() == pytest.approx(
        first[first["group"] == "control"]["emg"].mean())

    # --group limits the animals, with or without --by-group
    assert main(["psth", manifest, "-i", prep, "-o", str(tmp_path / "t"),
                 "--group", "treated"]) == 0
    only = pd.read_csv(tmp_path / "t" / "psth_ebcc_animals.csv")
    assert set(only["animal_id"]) == {"R303"}
    assert main(["psth", manifest, "-i", prep, "-o", str(tmp_path / "t"),
                 "--group", "nope"]) == 1


def test_psth_by_group_needs_groups(tmp_path, ebcc_csv, capsys):
    ebcc_csv(tmp_path / "data" / "R301_Session1.csv", np.full((3, N_BINS), 0.1))
    (tmp_path / "protocols").mkdir()
    (tmp_path / "protocols" / "ebcc.yaml").write_text(REPO_PROTOCOL.read_text())
    write_manifest(tmp_path / "manifest.yaml", tmp_path / "data")  # no groups
    manifest, prep = str(tmp_path / "manifest.yaml"), str(tmp_path / "prep")
    assert main(["preprocess", manifest, "-o", prep]) == 0
    assert main(["psth", manifest, "-i", prep, "--by-group"]) == 1
    assert "have no group" in capsys.readouterr().err


def test_trials_by_group(tmp_path, ebcc_csv):
    from meyer_et_al.visualization.waterfall import group_trial_matrix

    manifest, prep = _grouped_project(tmp_path, ebcc_csv)
    out = tmp_path / "trials"
    assert main(["trials", manifest, "-i", prep, "-o", str(out), "--by-group",
                 "--sessions", "1"]) == 0
    assert sorted(p.name for p in out.glob("*.png")) == [
        "trials_control_S01.png", "trials_treated_S01.png"]
    assert main(["trials", manifest, "-i", prep, "-o", str(tmp_path / "c"),
                 "--group", "control", "--sessions", "2"]) == 0
    assert sorted(p.name for p in (tmp_path / "c").glob("*.png")) == [
        "trials_R301_S02.png", "trials_R302_S02.png"]

    # --raw plots the recorded signal and writes separate files
    assert main(["trials", manifest, "-i", prep, "-o", str(out), "--by-group",
                 "--sessions", "1", "--raw"]) == 0
    assert sorted(p.name for p in out.glob("*_raw.png")) == [
        "trials_control_S01_raw.png", "trials_treated_S01_raw.png"]
    assert main(["trials", manifest, "-i", prep, "-o", str(out), "--animals", "R301",
                 "--sessions", "1", "--raw", "--no-clip"]) == 0
    assert (out / "trials_R301_S01_raw.png").exists()

    # trial-by-trial mean over included trials only; unequal session lengths
    centers = np.array([0.0, 1.0])
    a = np.array([[1.0, 1.0], [2.0, 2.0]])
    b = np.array([[3.0, 3.0], [9.0, 9.0], [5.0, 5.0]])
    ta = pd.DataFrame({"included": [True, True]})
    tb = pd.DataFrame({"included": [True, False, True]})
    _, mean, table = group_trial_matrix([(centers, a, ta), (centers, b, tb)])
    np.testing.assert_allclose(mean[:, 0], [2.0, 2.0, 5.0])  # trial 2 ignores b's excluded 9
    assert table["n_animals"].tolist() == [2, 1, 1]


def test_trials_cr_only_leaves_out_the_ur(tmp_path, ebcc_csv):
    from meyer_et_al.protocol import load_protocol
    from meyer_et_al.visualization.waterfall import cr_window_ms, trial_matrix

    time_ms = np.arange(1, N_BINS + 1) * BIN_WIDTH
    data = np.full((4, N_BINS), 0.1) + np.random.default_rng(7).normal(0, 0.01, (4, N_BINS))
    data[:, (time_ms > 1040) & (time_ms < 1140)] = 5.0  # a big UR after the US
    data[1, (time_ms > 800) & (time_ms < 900)] = 1.0  # a CR in trial 2
    ebcc_csv(tmp_path / "data" / "R301_Session1.csv", data)
    (tmp_path / "protocols").mkdir()
    (tmp_path / "protocols" / "ebcc.yaml").write_text(REPO_PROTOCOL.read_text())
    write_manifest(tmp_path / "manifest.yaml", tmp_path / "data")
    manifest, prep, out = (str(tmp_path / p) for p in ("manifest.yaml", "prep", "trials"))
    assert main(["preprocess", manifest, "-o", prep]) == 0

    # the window comes from the protocol: CS1early .. US1onset, from CS onset
    protocol = load_protocol(REPO_PROTOCOL)
    assert cr_window_ms(protocol) == (80.0, 475.0)
    full_centers, full, _ = trial_matrix(tmp_path / "prep" / "R301_S01.npz", protocol, 10.0)
    centers, values, trials = trial_matrix(tmp_path / "prep" / "R301_S01.npz", protocol,
                                           10.0, cr_only=True)
    assert centers[0] - 5 == 80 and centers[-1] + 5 <= 475  # whole bins, none past the US
    assert len(trials) == 4 and values.shape == (4, centers.size)
    np.testing.assert_allclose(values, full[:, np.isin(full_centers, centers)])
    assert values.max() < full.max()  # the UR is gone, the CR is the tallest thing left
    assert values[1].max() == values.max()

    # CLI: separate _cr files, default output unchanged
    assert main(["trials", manifest, "-i", prep, "-o", out, "--cr-only"]) == 0
    assert main(["trials", manifest, "-i", prep, "-o", out]) == 0
    assert sorted(p.name for p in (tmp_path / "trials").glob("*.png")) == [
        "trials_R301_S01.png", "trials_R301_S01_cr.png"]
    assert main(["trials", manifest, "-i", prep, "-o", out, "--cr-only",
                 "--bin-ms", "500"]) == 1  # bins wider than the window
