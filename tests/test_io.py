import numpy as np
import pytest

from meyer_et_al.io.readers import ReaderError, read_session_csv


def test_reads_header_and_trials(tmp_path, ebcc_csv, n_bins):
    data = np.random.default_rng(0).random((3, n_bins))
    session = read_session_csv(ebcc_csv(tmp_path / "R301_Session1.csv", data))

    assert session.trial_length_ms == 2000
    assert session.n_bins == n_bins
    assert session.header_bin_width_ms == 0.504
    assert session.bin_width_ms == pytest.approx(2000 / 3968)
    assert session.trial_numbers.tolist() == [1, 2, 3]
    np.testing.assert_allclose(session.data, data, rtol=1e-5)


def test_wrong_row_length_is_an_error(tmp_path, ebcc_csv, n_bins):
    path = ebcc_csv(tmp_path / "bad.csv", np.zeros((2, n_bins)))
    path.write_text(path.read_text() + "\n3,0.1,0.2,0.3,0.4,0.5,0.6")
    with pytest.raises(ReaderError, match="expected 3968 values"):
        read_session_csv(path)


def test_missing_behavior_section_is_an_error(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("Trial Length: ,2.0,sec.\nNumber of Bins: ,10\n")
    with pytest.raises(ReaderError, match="BEHAVIOR"):
        read_session_csv(path)


def test_millisecond_units(tmp_path, ebcc_csv, n_bins):
    path = ebcc_csv(tmp_path / "ms.csv", np.zeros((1, n_bins)))
    path.write_text(path.read_text().replace("2.000000,sec.", "2000,msec"))
    assert read_session_csv(path).trial_length_ms == 2000
